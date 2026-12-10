#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <vector>

#include <cuda_gl_interop.h>
#include <curand.h>

#include <raylib.h>

// Macro for nonnegative integer ceiling division.
#define ceil_div(a, b) (((a) + ((b) - 1)) / (b))

// --- Window & camera settings ---

constexpr unsigned INITIAL_WINDOW_WIDTH = 1280;
constexpr unsigned INITIAL_WINDOW_HEIGHT = 720;

constexpr float MIN_ZOOM = 0.2f;
constexpr float MAX_ZOOM = 12.0f;
constexpr float ZOOM_STRENGTH = 1.1f;

constexpr char APPLICATION_NAME[] = "CUDA + Raylib Rigidbody Simulation";

// --- Simulation settings ---

constexpr float SIM_WIDTH = 2400.0f;
constexpr float SIM_HEIGHT = 1350.0f;

constexpr unsigned DEFAULT_OBJECT_COUNT = 3000;
constexpr float OBJECT_RADIUS = 8.0f;

// Run the physics steps at a fixed rate. If a frame takes longer than one
// physics step, allow it to run at most 2 steps to catch up. If we allowed
// more, it could create a chain reaction of longer and longer frame times.
constexpr float PHYSICS_DT = 1.0f / 60.0f;
constexpr float MAX_FRAME_TIME = 2.0f * PHYSICS_DT;

constexpr float GRAVITY = 140.0f;

// Minimum speed required before bouncing is applied.
constexpr float BOUNCE_SPEED_THRESHOLD = 60.0f;
constexpr float BOUNCINESS = 0.1f;

// Apply a small amount of damping constantly, otherwise objects will never
// settle.
constexpr float DAMPING_PER_STEP = 0.999f;

// Terminal velocity.
constexpr float MAX_SPEED = 900.0f;

// Prevents explosions when objects overlap deeply.
constexpr float MAX_SEPARATION_PER_STEP = 0.2f;

// Controls how intense the separation force is for overlapping objects.
constexpr float SEPARATION_SPEED = 0.15f;
constexpr float SEPARATION_TOLERANCE = 0.02f;

// Prevents explosions when objects overlap deeply.
constexpr float MAX_SEPARATION_SPEED = 25.0f;

constexpr float FRICTION = 0.35f;

// Higher values make collisions stop objects more harshly.
constexpr float COLLISION_SHARE = 1.0f;

// Threads per block for both kernels.
constexpr unsigned THREADS_PER_BLOCK = 256;

// X offset, Y offset, red, green, and blue color.
constexpr unsigned QUASIRANDOM_DIMENSIONS = 5;

// --- Benchmark settings ---

constexpr char BENCHMARK_VERSION_NAME[] = "slow";
constexpr char BENCHMARK_OUTPUT_PATH[] = "output.csv";
constexpr int BENCHMARK_WARMUP_FRAMES = 60;
constexpr int BENCHMARK_MEASURE_FRAMES = 240;

// --- Data structures ---

// Represents the state of the application's 2D camera, which allows the user to
// pan and zoom.
struct SimCamera {
  float x, y, zoom;
};

// Represents one ball in the simulation. Since balls are rotationally
// symmetric, no rotation is needed.
struct SimBall {
  float2 position;
  float2 velocity;
  float radius;
  uchar4 color;
};

// Represents the texture that CUDA draws the simulation into.
struct RenderTarget {
  Texture2D texture;
  cudaGraphicsResource *resource;
  unsigned width, height;
};

// Represents the state of the simulation.
struct SimState {
  unsigned object_count;
  SimBall *buf_a;
  SimBall *buf_b;
  unsigned block_count;
  unsigned long long rng_offset;
};

// --- Device utility functions ---

// Clamps a value between a min and max value. std::clamp can't be called in
// device code, so we implement it ourselves.
__device__ float clampf(const float value, const float min, const float max) {
  return fminf(fmaxf(value, min), max);
}

// Dot product of a vector.
__device__ float dot2(const float2 a, const float2 b) {
  return a.x * b.x + a.y * b.y;
}

// Scale a vector by a scalar factor.
__device__ float2 scale2(const float2 v, const float factor) {
  return make_float2(v.x * factor, v.y * factor);
}

// Magnitude (length) of a vector.
__device__ float magnitude2(const float2 v) { return sqrtf(dot2(v, v)); }

// Determines whether two circles overlap, and computes the separation vector
// and overlap depth.
__device__ bool circles_overlap(const float2 position_a,
                                const float2 position_b, const float radius_a,
                                const float radius_b, float2 &separation,
                                float &depth) {
  const float dx = position_b.x - position_a.x;
  const float dy = position_b.y - position_a.y;

  const float radius_sum = radius_a + radius_b;
  const float distance_squared = dx * dx + dy * dy;
  if (distance_squared >= radius_sum * radius_sum)
    return false;

  const float distance = sqrtf(fmaxf(distance_squared, 1.0e-8f));

  separation = make_float2(dx / distance, dy / distance);
  depth = radius_sum - distance;

  return true;
}

// --- Kernels ---

// Applies bounce and friction for an object colliding with the simulation
// bounding walls.
__device__ void apply_wall_collision(float2 &velocity,
                                     const float2 separation) {
  // If the object is already moving away from the wall, no need to apply
  // bounce.
  const float separation_factor = dot2(velocity, separation);
  if (separation_factor >= 0.0f)
    return;

  // Do not apply bounce to slow moving objects, or they will never settle.
  const float bounciness =
      separation_factor < -BOUNCE_SPEED_THRESHOLD ? BOUNCINESS : 0.0f;
  const float separation_change = -(1.0f + bounciness) * separation_factor;

  velocity.x += separation.x * separation_change;
  velocity.y += separation.y * separation_change;

  // Apply friction along the tangent vector.
  const float2 tangent = make_float2(-separation.y, separation.x);
  const float max_friction_change = FRICTION * separation_change;
  const float friction_change = clampf(
      -dot2(velocity, tangent), -max_friction_change, max_friction_change);

  velocity.x += tangent.x * friction_change;
  velocity.y += tangent.y * friction_change;
}

// Checks if an object is hitting the wall, and applies bounce and friction if
// so.
__device__ void handle_wall_collision(float2 &position, float2 &velocity,
                                      const float radius) {
  if (position.x < radius) {
    position.x = radius;
    apply_wall_collision(velocity, make_float2(1.0f, 0.0f));
  } else if (position.x > SIM_WIDTH - radius) {
    position.x = SIM_WIDTH - radius;
    apply_wall_collision(velocity, make_float2(-1.0f, 0.0f));
  }

  if (position.y < radius) {
    position.y = radius;
    apply_wall_collision(velocity, make_float2(0.0f, 1.0f));
  } else if (position.y > SIM_HEIGHT - radius) {
    position.y = SIM_HEIGHT - radius;
    apply_wall_collision(velocity, make_float2(0.0f, -1.0f));
  }
}

// Called each simulation step. Uses one thread per object. Uses the naive
// O(n^2) algorithm to loop through every other object and perform physics
// calculations.
__global__ void step_sim(const SimBall *const objects_in,
                         SimBall *const objects_out,
                         const unsigned object_count, const float dt) {
  const unsigned object_index = blockDim.x * blockIdx.x + threadIdx.x;
  if (object_index >= object_count)
    return;

  SimBall object = objects_in[object_index];

  const float2 start_position = object.position;

  float2 velocity = object.velocity;

  // Velocity changes are accumulated over the loop. The collision velocity is
  // caused by collisions, and the separation velocity is caused by objects
  // overlapping.
  float2 collision_velocity_change = make_float2(0.0f, 0.0f);
  float2 separation_velocity_change = make_float2(0.0f, 0.0f);

  int collision_count = 0;
  float max_separation_speed = 0.0f;

  // Naive O(n^2) neighbor search: check every other object in the simulation.
  for (unsigned i = 0; i < object_count; i++) {
    if (i == object_index)
      continue;

    const SimBall other = objects_in[i];

    // Compute the separation vector and overlap depth if the objects
    // overlap.
    float2 separation;
    float depth;
    if (!circles_overlap(object.position, other.position, object.radius,
                         other.radius, separation, depth))
      continue;

    // Adjust the position to separate the objects. Separations from
    // multiple neighbors will combine with multiple loop iterations.
    object.position.x -= 0.5f * separation.x * depth;
    object.position.y -= 0.5f * separation.y * depth;

    // Velocity in the direction of separation.
    const float2 relative_velocity = make_float2(other.velocity.x - velocity.x,
                                                 other.velocity.y - velocity.y);
    const float separation_speed = dot2(relative_velocity, separation);

    // We want the separation to happen according to a factor of
    // SEPARATION_SPEED.
    const float wanted_separation_speed =
        fminf(SEPARATION_SPEED * fmaxf(depth - SEPARATION_TOLERANCE, 0.0f) / dt,
              MAX_SEPARATION_SPEED);

    // If we are already separating, no need to apply friction or bounce.
    if (separation_speed - wanted_separation_speed >= 0.0f)
      continue;

    // Accumulate collision counter and maximum separation speed.
    collision_count++;
    max_separation_speed = fmaxf(max_separation_speed, wanted_separation_speed);

    // Do not apply bounce to slow moving objects, or they will never
    // settle.
    const float bounciness =
        separation_speed < -BOUNCE_SPEED_THRESHOLD ? BOUNCINESS : 0.0f;

    // We assume both objects have equal mass, and therefore share half of
    // the velocity change.
    const float collision_change =
        -(1.0f + bounciness) * separation_speed * 0.5f;
    const float separation_change =
        (1.0f + bounciness) * wanted_separation_speed * 0.5f;

    collision_velocity_change.x -= separation.x * collision_change;
    collision_velocity_change.y -= separation.y * collision_change;
    separation_velocity_change.x -= separation.x * separation_change;
    separation_velocity_change.y -= separation.y * separation_change;

    // Apply friction along the tangent vector.
    const float2 tangent = make_float2(-separation.y, separation.x);
    const float max_friction_change = FRICTION * collision_change;
    const float friction_change =
        clampf(-0.5f * dot2(relative_velocity, tangent), -max_friction_change,
               max_friction_change);

    collision_velocity_change.x -= tangent.x * friction_change;
    collision_velocity_change.y -= tangent.y * friction_change;
  }

  // If we collided with more than one other object, we need to scale down the
  // collision velocity change by a factor of the number of objects. Otherwise a
  // large number of collisions will result in an explosion. This also makes
  // sense if you think about conservation of momentum.
  if (collision_count > 1) {
    const float share = COLLISION_SHARE / (float)collision_count;
    collision_velocity_change = scale2(collision_velocity_change, share);
  }

  // On the other hand, for the separation speed, we don't divide by the number
  // of objects. If we did, the pile would slowly compress down into a sheet at
  // the bottom.
  const float separation_speed = magnitude2(separation_velocity_change);

  // Scale the separation velocity down to match the max separation speed if it
  // exceeds it.
  if (separation_speed > max_separation_speed && separation_speed > 1.0e-6f)
    separation_velocity_change = scale2(
        separation_velocity_change, max_separation_speed / separation_speed);

  // Apply accumulated velocity changes.
  velocity.x += collision_velocity_change.x + separation_velocity_change.x;
  velocity.y += collision_velocity_change.y + separation_velocity_change.y;

  // Apply the new position, but clamp the overall separation to prevent
  // explosions.
  object.position.x = start_position.x +
                      clampf(object.position.x - start_position.x,
                             -MAX_SEPARATION_PER_STEP, MAX_SEPARATION_PER_STEP);
  object.position.y = start_position.y +
                      clampf(object.position.y - start_position.y,
                             -MAX_SEPARATION_PER_STEP, MAX_SEPARATION_PER_STEP);

  // Apply gravity and damping.
  velocity.y += GRAVITY * dt;

  // Damping factor is per step instead of per time, so we convert dt into
  // steps.
  const float damping = powf(DAMPING_PER_STEP, dt / PHYSICS_DT);
  velocity.x *= damping;
  velocity.y *= damping;

  // Apply speed limit (terminal velocity).
  const float speed_squared = dot2(velocity, velocity);
  if (speed_squared > MAX_SPEED * MAX_SPEED)
    velocity = scale2(velocity, MAX_SPEED / sqrtf(speed_squared));

  // Calculate new position by integrating velocity.
  float2 new_position = make_float2(object.position.x + velocity.x * dt,
                                    object.position.y + velocity.y * dt);

  // Calculate wall bounce and friction based on the object's velocity.
  float2 wall_velocity = velocity;
  handle_wall_collision(new_position, wall_velocity, object.radius);

  // Calculate the new velocity based on how far the object actually moved,
  // after all collisions have been processed.
  float2 actual_velocity = make_float2(
      (new_position.x - start_position.x) / dt + (wall_velocity.x - velocity.x),
      (new_position.y - start_position.y) / dt +
          (wall_velocity.y - velocity.y));

  // The intended speed is the computed speed based on collisions and gravity.
  // The actual speed is what is implied by the object's actual movement. If the
  // actual speed is greater than the intended speed, it means the object's
  // movement was dominated by collisions, and therefore the object is in the
  // pile and should settle down to avoid squashing and explosions. So we scale
  // the velocity down.
  const float intended_speed = magnitude2(velocity);
  const float actual_speed = magnitude2(actual_velocity);
  if (actual_speed > intended_speed && actual_speed > 1.0e-6f)
    actual_velocity = scale2(actual_velocity, intended_speed / actual_speed);

  // Apply the new values to the output buffer.
  object.position = new_position;
  object.velocity = actual_velocity;
  objects_out[object_index] = object;
}

// Called each simulation step, one thread per output pixel. Draws objects by
// writing pixels to a target texture. This is simple, efficient, and scales to
// a large number of objects. We could draw instanced meshes with Raylib
// instead, but it would not scale all the way to millions of objects due to
// limitations of the API and the fact that it requires copying data through the
// host. This approach scales well because it scales with the number of pixels
// and does not blow up in complexity the way meshes would if millions needed to
// be drawn.
__global__ void draw_objects(const cudaSurfaceObject_t surface,
                             const SimBall *const objects,
                             const unsigned object_count, const unsigned width,
                             const unsigned height, const SimCamera &camera) {
  const unsigned x = blockDim.x * blockIdx.x + threadIdx.x;
  const unsigned y = blockDim.y * blockIdx.y + threadIdx.y;
  if (x >= width || y >= height)
    return;

  // Convert center of pixel to point in world space.
  const float px = camera.x + (x + 0.5f) / camera.zoom;
  const float py = camera.y + (y + 0.5f) / camera.zoom;

  // Draw the wall in world units so it's always the same thickness regardless
  // of zoom.
  const float wall_thickness = 3.0f / camera.zoom;
  const uchar4 outside_color = make_uchar4(12, 14, 18, 255);
  const uchar4 wall_color = make_uchar4(64, 70, 82, 255);
  const uchar4 inside_color = make_uchar4(20, 24, 32, 255);

  const bool inWorld =
      px >= 0.0f && px <= SIM_WIDTH && py >= 0.0f && py <= SIM_HEIGHT;
  const bool inFrame =
      px >= -wall_thickness && px <= SIM_WIDTH + wall_thickness &&
      py >= -wall_thickness && py <= SIM_HEIGHT + wall_thickness;

  // Base pixel color based on whether it's inside, outside, or wall.
  uchar4 pixel_color =
      inWorld ? inside_color : (inFrame ? wall_color : outside_color);

  if (inWorld) {
    for (unsigned i = 0; i < object_count; i++) {
      const SimBall obj = objects[i];
      const float dx = px - obj.position.x;
      const float dy = py - obj.position.y;
      // If the pixel is inside the circle, make it the color of the object.
      if (dx * dx + dy * dy <= obj.radius * obj.radius) {
        pixel_color = obj.color;
        break;
      }
    }
  }

  // Write the pixel to the texture.
  surf2Dwrite(pixel_color, surface, x * sizeof(uchar4), y);
}

// --- Host utility functions ---

// Utility function to exit upon CUDA errors.
void check_cuda(cudaError err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

// Utility function to exit upon cuRAND errors.
void check_curand(curandStatus_t status) {
  if (status != CURAND_STATUS_SUCCESS) {
    std::fprintf(stderr, "cuRAND error: %d\n", (int)status);
    std::exit(1);
  }
}

// Utility function to set up CUDA/OpenGL interop.
bool setup_cuda_gl() {
  constexpr unsigned MAX_GL_DEVICES = 8;
  unsigned gl_device_count;
  int gl_devices[MAX_GL_DEVICES];
  check_cuda(cudaGLGetDevices(&gl_device_count, gl_devices, MAX_GL_DEVICES,
                              cudaGLDeviceListAll));
  if (gl_device_count == 0)
    return false;
  check_cuda(cudaSetDevice(gl_devices[0]));
  return true;
}

// Creates a camera centered on the bounding box of the simulation.
SimCamera setup_camera() {
  const float small_dim = std::min((float)GetScreenWidth() / SIM_WIDTH,
                                   (float)GetScreenHeight() / SIM_HEIGHT);
  const float zoom = std::clamp(small_dim, MIN_ZOOM, MAX_ZOOM);

  const float x = (SIM_WIDTH - (float)GetScreenWidth() / zoom) * 0.5f;
  const float y = (SIM_HEIGHT - (float)GetScreenHeight() / zoom) * 0.5f;

  return {x, y, zoom};
}

// --- Simulation state ---

// Creates a quasirandom distribution of objects inside the simulation
// boundaries.
std::vector<SimBall>
fill_objects_quasirandom(const unsigned long long rng_offset,
                         const unsigned object_count) {
  std::vector<float> points(QUASIRANDOM_DIMENSIONS * object_count);

  // Generate quasirandom data of the correct dimensions.
  curandGenerator_t generator;
  check_curand(
      curandCreateGenerator(&generator, CURAND_RNG_QUASI_SCRAMBLED_SOBOL32));
  check_curand(curandSetQuasiRandomGeneratorDimensions(generator,
                                                       QUASIRANDOM_DIMENSIONS));
  check_curand(curandSetGeneratorOffset(generator, rng_offset));
  check_curand(curandGenerateUniform(generator, points.data(),
                                     QUASIRANDOM_DIMENSIONS * object_count));
  check_curand(curandDestroyGenerator(generator));

  // The data is laid out contiguously with each dimension together.
  const float *offset_x = points.data();
  const float *offset_y = points.data() + object_count;
  const float *color_r = points.data() + 2 * object_count;
  const float *color_g = points.data() + 3 * object_count;
  const float *color_b = points.data() + 4 * object_count;

  // Use the quasirandom data to nudge the points off of their grid lines. If we
  // just used pure quasirandom points then some objects would overlap.
  const unsigned grid_cols =
      std::sqrt(object_count * SIM_WIDTH / SIM_HEIGHT) + 0.5f;
  const unsigned grid_rows = ceil_div(object_count, grid_cols);
  const float cell_width = SIM_WIDTH / grid_cols;
  const float cell_height = SIM_HEIGHT / grid_rows;

  // Maintain a gap between objects.
  const float gap_x = std::max(cell_width - 2.0f * OBJECT_RADIUS - 0.5f, 0.0f);
  const float gap_y = std::max(cell_height - 2.0f * OBJECT_RADIUS - 0.5f, 0.0f);

  std::vector<SimBall> objects(object_count);
  for (unsigned i = 0; i < object_count; i++) {
    const float x =
        ((i % grid_cols) + 0.5f) * cell_width + (offset_x[i] - 0.5f) * gap_x;
    const float y =
        ((i / grid_cols) + 0.5f) * cell_height + (offset_y[i] - 0.5f) * gap_y;

    // Use the random data to generate a unique color.
    const uchar4 color =
        make_uchar4((unsigned char)(60 + 195 * color_r[i]),
                    (unsigned char)(60 + 195 * color_g[i]),
                    (unsigned char)(80 + 175 * color_b[i]), 255);

    objects[i] = {make_float2(x, y), make_float2(0.0f, 0.0f), OBJECT_RADIUS,
                  color};
  }

  return objects;
}

// Initializes the simulation state and copies data to the GPU using a double
// buffer.
SimState create_simulation(const unsigned object_count) {
  SimState sim;
  sim.object_count = object_count;
  sim.block_count = ceil_div(object_count, THREADS_PER_BLOCK);
  sim.rng_offset = 0;

  std::vector<SimBall> objects =
      fill_objects_quasirandom(sim.rng_offset, object_count);

  check_cuda(cudaMalloc(&sim.buf_a, object_count * sizeof(*sim.buf_a)));
  check_cuda(cudaMalloc(&sim.buf_b, object_count * sizeof(*sim.buf_b)));
  check_cuda(cudaMemcpy(sim.buf_a, objects.data(),
                        object_count * sizeof(*sim.buf_a),
                        cudaMemcpyHostToDevice));

  return sim;
}

// Resets the simulation state, but creates a new RNG offset to randomize object
// positions.
void reset_simulation(SimState &sim) {
  sim.rng_offset += QUASIRANDOM_DIMENSIONS * sim.object_count;

  const std::vector<SimBall> objects =
      fill_objects_quasirandom(sim.rng_offset, sim.object_count);
  check_cuda(cudaMemcpy(sim.buf_a, objects.data(),
                        sim.object_count * sizeof(*sim.buf_a),
                        cudaMemcpyHostToDevice));
}

// Counts how many physics steps occurred for benchmarking.
static unsigned benchmark_physics_steps = 0;

// Runs one physics step.
void step_simulation(SimState &sim) {
  benchmark_physics_steps++;

  step_sim<<<sim.block_count, THREADS_PER_BLOCK>>>(
      sim.buf_a, sim.buf_b, sim.object_count, PHYSICS_DT);
  check_cuda(cudaGetLastError());
  std::swap(sim.buf_a, sim.buf_b);
}

// Frees the simulation GPU buffers.
void destroy_simulation(SimState &sim) {
  check_cuda(cudaFree(sim.buf_a));
  check_cuda(cudaFree(sim.buf_b));
}

// --- Frame handlers ---

// Called each frame. Handles camera panning and zooming.
void handle_camera(Vector2 &last_mouse_pos, SimCamera &camera) {
  const Vector2 mouse_pos = GetMousePosition();

  // Zoom the camera using the scroll wheel.
  const float scroll = GetMouseWheelMove();
  if (scroll != 0.0f) {
    const float anchor_x = camera.x + mouse_pos.x / camera.zoom;
    const float anchor_y = camera.y + mouse_pos.y / camera.zoom;

    const float new_zoom = camera.zoom * std::pow(ZOOM_STRENGTH, scroll);
    camera.zoom = std::clamp(new_zoom, MIN_ZOOM, MAX_ZOOM);

    camera.x = anchor_x - mouse_pos.x / camera.zoom;
    camera.y = anchor_y - mouse_pos.y / camera.zoom;
  }

  // If the left mouse button is held, pan the camera.
  if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
    camera.x -= (mouse_pos.x - last_mouse_pos.x) / camera.zoom;
    camera.y -= (mouse_pos.y - last_mouse_pos.y) / camera.zoom;
  }

  // Prevent the camera from panning away from the simulation bounds.
  const float view_width = (float)GetScreenWidth() / camera.zoom;
  const float view_height = (float)GetScreenHeight() / camera.zoom;

  const float keep_width = 0.5f * std::min(view_width, SIM_WIDTH);
  const float keep_height = 0.5f * std::min(view_height, SIM_HEIGHT);

  camera.x =
      std::clamp(camera.x, keep_width - view_width, SIM_WIDTH - keep_width);
  camera.y =
      std::clamp(camera.y, keep_height - view_height, SIM_HEIGHT - keep_height);

  // Keep the last mouse position up to date.
  last_mouse_pos = mouse_pos;
}

// Called each frame. Uses CUDA OpenGL interop to draw to a Raylib texture, then
// uses Raylib to render the texture.
void draw_simulation(RenderTarget &target, const SimBall *const objects,
                     const unsigned object_count, const SimCamera &camera) {
  check_cuda(cudaGraphicsMapResources(1, &target.resource, 0));

  cudaArray_t array;
  check_cuda(
      cudaGraphicsSubResourceGetMappedArray(&array, target.resource, 0, 0));

  // A surface object wraps the mapped array so the kernel can write to it.
  cudaResourceDesc resource_desc = {};
  resource_desc.resType = cudaResourceTypeArray;
  resource_desc.res.array.array = array;

  cudaSurfaceObject_t surface;
  check_cuda(cudaCreateSurfaceObject(&surface, &resource_desc));

  // Invoke the draw kernel (one thread per pixel).
  const dim3 block(16, 16);
  const dim3 grid(ceil_div(target.width, block.x),
                  ceil_div(target.height, block.y));
  draw_objects<<<grid, block>>>(surface, objects, object_count, target.width,
                                target.height, camera);
  check_cuda(cudaGetLastError());

  check_cuda(cudaGraphicsUnmapResources(1, &target.resource, 0));
  check_cuda(cudaDestroySurfaceObject(surface));

  // Use Raylib to draw the prepared texture.
  DrawTexture(target.texture, 0, 0, WHITE);
}

// Called each frame. Draws the text in the top left.
void draw_hud(const unsigned object_count) {
  DrawText(APPLICATION_NAME, 12, 12, 20, RAYWHITE);
  DrawText(TextFormat("%u objects - drag to pan, scroll to zoom, R to reset",
                      object_count),
           12, 36, 16, LIGHTGRAY);
  DrawText(TextFormat("%i FPS", GetFPS()), 12, 58, 16, LIGHTGRAY);
}

// Creates an OpenGL texture and registers it with CUDA.
void create_texture(RenderTarget &target, const unsigned width,
                    const unsigned height) {
  const Image image = GenImageColor(width, height, BLACK);
  target.texture = LoadTextureFromImage(image);
  UnloadImage(image);
  target.width = width;
  target.height = height;
  check_cuda(cudaGraphicsGLRegisterImage(
      &target.resource, target.texture.id, GL_TEXTURE_2D,
      cudaGraphicsRegisterFlagsSurfaceLoadStore));
}

// Unregisters the texture from CUDA and frees its memory.
void destroy_texture(RenderTarget &target) {
  check_cuda(cudaGraphicsUnregisterResource(target.resource));
  UnloadTexture(target.texture);
}

// Called each frame.
void frame(Vector2 &last_mouse_pos, SimCamera &camera, double &unsimulated_time,
           RenderTarget &target, SimState &sim) {
  // Handle accumulated time.
  const float frame_time = std::min(GetFrameTime(), MAX_FRAME_TIME);
  unsimulated_time += frame_time;

  // Resize texture if window was resized.
  const unsigned window_width = GetScreenWidth();
  const unsigned window_height = GetScreenHeight();
  if (window_width > 0 && window_height > 0 &&
      (window_width != target.width || window_height != target.height)) {
    destroy_texture(target);
    create_texture(target, window_width, window_height);
  }

  handle_camera(last_mouse_pos, camera);

  // Restart the simulation when the R key is pressed.
  if (IsKeyPressed(KEY_R))
    reset_simulation(sim);

  // Run physics steps for the accumulated time.
  while (unsimulated_time >= PHYSICS_DT) {
    step_simulation(sim);
    unsimulated_time -= PHYSICS_DT;
  }

  BeginDrawing();

  ClearBackground(BLACK);

  draw_simulation(target, sim.buf_a, sim.object_count, camera);
  draw_hud(sim.object_count);

  EndDrawing();
}

// Adds one row of benchmark data to the output file.
bool add_benchmark_data(const unsigned object_count, const int width,
                        const int height, const SimCamera &camera,
                        const double seconds, const unsigned physics_steps) {
  // Check if benchmark output file is empty.
  std::ifstream file_test(BENCHMARK_OUTPUT_PATH);
  const bool is_empty =
      !(file_test.good() && file_test.peek() != std::char_traits<char>::eof());
  file_test.close();

  std::ofstream file(BENCHMARK_OUTPUT_PATH, std::ios::app);
  if (!file) {
    std::fprintf(stderr, "error: could not open %s for writing\n",
                 BENCHMARK_OUTPUT_PATH);
    return false;
  }

  // CSV header row.
  if (is_empty) {
    file << "version,object_count,window_width,window_height,camera_x,"
            "camera_y,camera_zoom,warmup_frames,measured_frames,"
            "elapsed_seconds,physics_steps,physics_steps_per_second,"
            "average_fps,average_frame_ms,sim_width,sim_height,"
            "object_radius\n";
  }

  // Write benchmark data.
  file << BENCHMARK_VERSION_NAME << ',' << object_count << ',' << width << ','
       << height << ',' << std::fixed << std::setprecision(6) << camera.x << ','
       << camera.y << ',' << camera.zoom << ',' << BENCHMARK_WARMUP_FRAMES
       << ',' << BENCHMARK_MEASURE_FRAMES << ',' << seconds << ','
       << physics_steps << ',';
  if (seconds > 0.0) {
    file << (physics_steps / seconds) << ','
         << (BENCHMARK_MEASURE_FRAMES / seconds) << ','
         << (1000.0 * seconds / BENCHMARK_MEASURE_FRAMES);
  } else {
    file << "0,0,0";
  }

  file << ',' << SIM_WIDTH << ',' << SIM_HEIGHT << ',' << OBJECT_RADIUS << '\n';

  return true;
}

// Prints program usage.
void print_usage(const char *program) {
  std::fprintf(stderr, "usage: %s [object_count] [--benchmark]\n", program);
}

// Parse arguments (object count and benchmark flag).
bool parse_args(const int argc, char **argv, unsigned &object_count,
                bool &do_benchmark) {
  int arg = 1;
  if (arg < argc && std::strncmp(argv[arg], "--", 2) != 0) {
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(argv[arg], &end, 10);
    if (end == argv[arg] || *end != '\0' || parsed == 0 ||
        parsed > std::numeric_limits<unsigned>::max()) {
      std::fprintf(stderr, "error: invalid object count '%s'\n", argv[arg]);
      print_usage(argv[0]);
      return false;
    }
    object_count = (unsigned)parsed;
    arg++;
  }
  if (arg < argc && std::strcmp(argv[arg], "--benchmark") == 0) {
    do_benchmark = true;
    arg++;
  }
  if (arg != argc) {
    print_usage(argv[0]);
    return false;
  }

  return true;
}

int main(int argc, char **argv) {
  unsigned object_count = DEFAULT_OBJECT_COUNT;
  bool do_benchmark = false;
  if (!parse_args(argc, argv, object_count, do_benchmark))
    return 1;

  // Initialize window and make it resizeable.
  SetConfigFlags(FLAG_WINDOW_RESIZABLE);
  InitWindow(INITIAL_WINDOW_WIDTH, INITIAL_WINDOW_HEIGHT, APPLICATION_NAME);

  // Set up CUDA/OpenGL interop.
  if (!setup_cuda_gl()) {
    std::fprintf(stderr,
                 "error: no CUDA device associated with OpenGL context\n");
    CloseWindow();
    return 1;
  }

  // Initialize the texture that CUDA draws into.
  RenderTarget target;
  create_texture(target, INITIAL_WINDOW_WIDTH, INITIAL_WINDOW_HEIGHT);

  // Create simulation state on the GPU.
  SimState sim = create_simulation(object_count);

  // State for each frame.
  SimCamera camera = setup_camera();
  Vector2 last_mouse_pos = GetMousePosition();
  double unsimulated_time = 0.0;

  if (do_benchmark) {
    // Keep benchmark conditions the same across all runs.
    SetTargetFPS(0);
    camera.x = 0.0f;
    camera.y = 0.0f;
  }

  int benchmark_frame = 0;
  bool benchmark_timing = false;
  bool benchmark_done = false;
  std::chrono::steady_clock::time_point benchmark_start;
  double benchmark_seconds = 0.0;

  // Main window loop.
  while (!WindowShouldClose()) {
    frame(last_mouse_pos, camera, unsimulated_time, target, sim);

    if (!do_benchmark)
      continue;

    benchmark_frame++;
    if (!benchmark_timing && benchmark_frame >= BENCHMARK_WARMUP_FRAMES) {
      check_cuda(cudaDeviceSynchronize());
      benchmark_physics_steps = 0;
      benchmark_start = std::chrono::steady_clock::now();
      benchmark_timing = true;
    } else if (benchmark_timing &&
               benchmark_frame >=
                   BENCHMARK_WARMUP_FRAMES + BENCHMARK_MEASURE_FRAMES) {
      check_cuda(cudaDeviceSynchronize());
      benchmark_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        benchmark_start)
              .count();
      benchmark_done = true;
      break;
    }
  }

  int exit_code = 0;
  if (do_benchmark && benchmark_done) {
    if (!add_benchmark_data(object_count, GetScreenWidth(), GetScreenHeight(),
                            camera, benchmark_seconds, benchmark_physics_steps))
      exit_code = 1;
  }

  destroy_texture(target);
  destroy_simulation(sim);

  CloseWindow();

  return exit_code;
}
