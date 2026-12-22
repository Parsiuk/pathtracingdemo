// Vulkan hardware path tracing demo (VK_KHR_ray_tracing_pipeline).
#define _GNU_SOURCE
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define FRAMES 2
#define MAX_SWAP_IMAGES 16
#define MAX_ACCUM 16384 // stop tracing once the still image has converged
#define DENOISE_SAMPLES 512 // the denoiser has faded out by then; see shaders/compose.comp
#define LAYERS 3 // images mixed in a glass pixel; must match shaders/frame.glsl
#define BLOOM_LEVELS 6 // must match shaders/frame.glsl
#define TILE_ROW 128 // workgroups per row in the glass tile list; must match shaders/frame.glsl
#define ATROUS_PASSES 5 // odd, so that the result ends up in filterB
#define COUNT(a) ((uint32_t)(sizeof(a) / sizeof((a)[0])))
#define VK(x) check((x), #x, __LINE__)

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("error: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static void check(VkResult r, const char *what, int line) {
    if (r < 0) die("main.c:%d: %s returned VkResult %d", line, what, r);
}

// ---------------------------------------------------------------- scene

enum { SPHERE, BOX, CYLINDER };
enum { MATTE, METAL, GLASS, LIGHT, CHECKER };

typedef struct { // must match Prim in shaders/common.glsl
    float center[3], shape;
    float size[3], yaw; // sphere: radius | box: half extents | cylinder: radius, half height
    float color[3], material;
    float emission[3], roughness;
} Prim;

// Lights must come first and must be spheres; the shader samples prims[0 .. LIGHT_COUNT-1].
#define LIGHT_COUNT 4
static const Prim scene[] = {
    // centre                  shape     size                 yaw    colour                material  emission            roughness
    {{ 0.0f, 5.4f,  1.8f},  SPHERE,   {0.60f, 0, 0},          0,    {0, 0, 0},            LIGHT,   {14.0f, 11.0f, 8.0f}, 0}, // warm white
    {{-4.3f, 2.7f, -1.4f},  SPHERE,   {0.35f, 0, 0},          0,    {0, 0, 0},            LIGHT,   {26.0f, 0.3f, 7.0f},  0}, // magenta
    {{ 4.3f, 2.5f, -1.2f},  SPHERE,   {0.35f, 0, 0},          0,    {0, 0, 0},            LIGHT,   {0.2f, 9.0f, 26.0f},  0}, // cyan
    {{ 0.6f, 0.2f,  2.9f},  SPHERE,   {0.20f, 0, 0},          0,    {0, 0, 0},            LIGHT,   {0.4f, 14.0f, 0.8f},  0}, // green

    {{ 0.0f,-0.5f,  0.0f},  BOX,      {9.0f, 0.5f, 9.0f},     0,    {0.75f,0.75f,0.75f},  CHECKER, {0}, 0},     // floor
    {{ 0.0f, 3.0f, -4.2f},  BOX,      {9.0f, 3.5f, 0.2f},     0,    {0.70f,0.70f,0.70f},  MATTE,   {0}, 0},     // back wall

    {{ 0.3f, 1.3f, -1.5f},  SPHERE,   {1.30f, 0, 0},          0,    {0.95f,0.95f,0.96f},  METAL,   {0}, 0},     // mirror
    {{-1.0f, 0.9f,  1.4f},  SPHERE,   {0.90f, 0, 0},          0,    {1.0f, 1.0f, 1.0f},   GLASS,   {0}, 0},     // clear glass
    {{ 3.7f, 0.5f,  1.7f},  SPHERE,   {0.50f, 0, 0},          0,    {0.80f,0.12f,0.08f},  MATTE,   {0}, 0},     // red
    {{ 2.8f, 0.8f, -0.6f},  BOX,      {0.80f, 0.80f, 0.80f},  0.5f, {1.00f,0.77f,0.34f},  METAL,   {0}, 0.35f}, // gold
    {{-2.7f, 0.46f, 2.1f},  BOX,      {0.45f, 0.45f, 0.45f},  0.4f, {0.95f,0.45f,0.08f},  GLASS,   {0}, 0},     // amber glass
    {{-4.6f, 0.6f,  0.6f},  BOX,      {0.60f, 0.60f, 0.60f}, -0.3f, {0.15f,0.25f,0.80f},  MATTE,   {0}, 0},     // blue
    {{-2.7f, 1.1f, -1.2f},  CYLINDER, {0.70f, 1.10f, 0},      0,    {0.95f,0.64f,0.54f},  METAL,   {0}, 0.45f}, // copper
    {{ 1.9f, 0.61f, 1.7f},  CYLINDER, {0.45f, 0.60f, 0},      0,    {0.15f,0.80f,0.75f},  GLASS,   {0}, 0},     // teal glass
    {{ 4.9f, 0.9f, -2.0f},  CYLINDER, {0.50f, 0.90f, 0},      0,    {0.80f,0.80f,0.75f},  MATTE,   {0}, 0},     // white
};

_Static_assert(sizeof scene / sizeof scene[0] <= 62, "surfaceId in trace.rgen has room for 62 prims");

static VkAabbPositionsKHR prim_bounds(const Prim *p) {
    float e[3];
    if (p->shape == SPHERE) {
        e[0] = e[1] = e[2] = p->size[0];
    } else if (p->shape == BOX) {
        float c = fabsf(cosf(p->yaw)), s = fabsf(sinf(p->yaw));
        e[0] = c * p->size[0] + s * p->size[2];
        e[1] = p->size[1];
        e[2] = s * p->size[0] + c * p->size[2];
    } else {
        e[0] = e[2] = p->size[0];
        e[1] = p->size[1];
    }
    const float pad = 1e-3f, *c = p->center;
    return (VkAabbPositionsKHR){c[0] - e[0] - pad, c[1] - e[1] - pad, c[2] - e[2] - pad,
                                c[0] + e[0] + pad, c[1] + e[1] + pad, c[2] + e[2] + pad};
}

// ---------------------------------------------------------------- state

typedef struct { float pos[4], right[4], up[4], forward[4]; } View; // pos[3]: exposure

typedef struct { // must match Frame in shaders/frame.glsl
    View view, prev;
    uint32_t accumulated, spp, seed, light_count;
    uint32_t denoise, same_view, history_valid, taa;
    float jitter[2], prev_jitter[2];
    uint32_t taa_valid, post, tile_stamp, pad;
} Frame;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceAddress addr;
    void *map; // only for host-visible buffers
} Buffer;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} Image;

typedef struct {
    VkAccelerationStructureKHR as;
    Buffer buf, scratch;
} Accel;

// Effect i has bit 1 << i (POST_* in shaders/frame.glsl) and key i + 1.
static const char *const post_names[] = {"bloom", "sharpen", "aberration", "vignette", "grain"};
#define POST_ALL ((1u << COUNT(post_names)) - 1)

static struct {
    int width, height, gpu, max_frames, motion;
    uint32_t spp, post; // post: one bit per entry of post_names
    bool validate, vsync, denoise, taa;
    const char *screenshot;
} opt = {.width = 1920, .height = 1080, .gpu = -1, .spp = 0, .vsync = true, .denoise = true, .taa = true, .post = POST_ALL};
static bool post_enabled = true;

static GLFWwindow *window;
static VkInstance inst;
static VkDebugUtilsMessengerEXT messenger;
static int validation_errors;
static VkSurfaceKHR surface;
static VkPhysicalDevice phys;
static VkPhysicalDeviceMemoryProperties mem_props;
static VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
static VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
static VkDevice dev;
static uint32_t qfam;
static VkQueue queue;
static VkCommandPool pool;

static Buffer tile_buf, frame_buf, prim_buf, aabb_buf, inst_buf, sbt_buf;
static Accel blas, tlas;
static VkDescriptorSetLayout set_layout;
static VkDescriptorPool desc_pool;
static VkDescriptorSet desc_sets[2]; // the history images swap roles between the two
static VkPipelineLayout pipe_layout;
static VkPipeline pipeline, temporal_pipe, atrous_pipe, taa_pipe, compose_pipe, bloom_pipe, post_pipe;
static VkStridedDeviceAddressRegionKHR sbt_rgen, sbt_miss, sbt_hit, sbt_call;

static uint32_t W, H; // render size, equal to the swapchain size
static Image accum_img, out_img;
static Image noisy_img, albedo_img, motion_img, filter_img[2], gbuf_img[2], hist_img[2], moment_img[2], taa_img[2];
static Image hdr_img, bloom_img[BLOOM_LEVELS];
static View history_view; // camera of the last denoised frame
static float history_jitter[2];
static bool history_valid, taa_valid;
static int parity; // which half of the paired images the next denoised frame writes

static VkSwapchainKHR swapchain;
static uint32_t swap_count;
static VkImage swap_images[MAX_SWAP_IMAGES];
static VkSemaphore render_done[MAX_SWAP_IMAGES]; // per image: presentation may still hold it
static struct {
    VkCommandBuffer cmd;
    VkSemaphore acquired;
    VkFence fence;
} frames[FRAMES];

#define RT_FUNCS(X)                          \
    X(vkCreateAccelerationStructureKHR)      \
    X(vkDestroyAccelerationStructureKHR)     \
    X(vkGetAccelerationStructureBuildSizesKHR) \
    X(vkGetAccelerationStructureDeviceAddressKHR) \
    X(vkCmdBuildAccelerationStructuresKHR)   \
    X(vkCreateRayTracingPipelinesKHR)        \
    X(vkGetRayTracingShaderGroupHandlesKHR)  \
    X(vkCmdTraceRaysKHR)
#define X(f) static PFN_##f p_##f;
RT_FUNCS(X)
#undef X

// ---------------------------------------------------------------- instance and device

static VKAPI_ATTR VkBool32 VKAPI_CALL on_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                 VkDebugUtilsMessageTypeFlagsEXT type,
                                                 const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    (void)type, (void)user;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) validation_errors++;
    fprintf(stderr, "[vulkan] %s\n", data->pMessage);
    return VK_FALSE;
}

static void create_instance(void) {
    const char *exts[16], *layer = "VK_LAYER_KHRONOS_validation";
    uint32_t n = 0;
    if (window) {
        const char **g = glfwGetRequiredInstanceExtensions(&n);
        if (!g || n > COUNT(exts) - 1) die("GLFW cannot create Vulkan surfaces here");
        memcpy(exts, g, n * sizeof *g);
    }
    if (opt.validate) {
        VkLayerProperties layers[64];
        uint32_t count = COUNT(layers);
        bool found = false;
        vkEnumerateInstanceLayerProperties(&count, layers);
        for (uint32_t i = 0; i < count; i++) found |= !strcmp(layers[i].layerName, layer);
        if (!found) die("--validate needs %s (Debian: vulkan-validationlayers)", layer);
        exts[n++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    }
    VkDebugUtilsMessengerCreateInfoEXT dbg = {
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = on_message};
    VK(vkCreateInstance(&(VkInstanceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = opt.validate ? &dbg : NULL,
        .pApplicationInfo = &(VkApplicationInfo){.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                                 .pApplicationName = "raytracer",
                                                 .apiVersion = VK_API_VERSION_1_2},
        .enabledLayerCount = opt.validate, .ppEnabledLayerNames = &layer,
        .enabledExtensionCount = n, .ppEnabledExtensionNames = exts}, NULL, &inst));
    if (opt.validate) {
        PFN_vkCreateDebugUtilsMessengerEXT create =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(inst, "vkCreateDebugUtilsMessengerEXT");
        VK(create(inst, &dbg, NULL, &messenger));
    }
}

static const char *dev_exts[] = {
    VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
    VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
    VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    VK_KHR_SWAPCHAIN_EXTENSION_NAME, // last: unused without a window
};

// Returns NULL and sets *family if the device can run the demo, otherwise the reason it cannot.
static const char *device_problem(VkPhysicalDevice d, uint32_t *family) {
    uint32_t n = 0, need = COUNT(dev_exts) - (window ? 0 : 1), have = 0;
    vkEnumerateDeviceExtensionProperties(d, NULL, &n, NULL);
    VkExtensionProperties *e = calloc(n + 1, sizeof *e);
    vkEnumerateDeviceExtensionProperties(d, NULL, &n, e);
    for (uint32_t i = 0; i < need; i++)
        for (uint32_t j = 0; j < n; j++)
            if (!strcmp(dev_exts[i], e[j].extensionName)) { have++; break; }
    free(e);
    if (have < need) return "missing ray tracing or swapchain extensions";

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, .pNext = &rt};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, .pNext = &as};
    VkPhysicalDeviceFeatures2 f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &bda};
    vkGetPhysicalDeviceFeatures2(d, &f);
    if (!rt.rayTracingPipeline || !as.accelerationStructure || !bda.bufferDeviceAddress) return "missing ray tracing features";
    if (!f.features.shaderStorageImageArrayDynamicIndexing || !f.features.shaderStorageImageExtendedFormats)
        return "missing storage image features";

    VkQueueFamilyProperties q[16];
    n = COUNT(q);
    vkGetPhysicalDeviceQueueFamilyProperties(d, &n, q);
    const VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t i = 0; i < n; i++) {
        VkBool32 present = VK_TRUE;
        if (window) vkGetPhysicalDeviceSurfaceSupportKHR(d, i, surface, &present);
        if ((q[i].queueFlags & want) == want && present) {
            *family = i;
            return NULL;
        }
    }
    return "no queue that can both render and present";
}

static void create_device(void) {
    VkPhysicalDevice list[16];
    uint32_t n = COUNT(list);
    vkEnumeratePhysicalDevices(inst, &n, list);
    if (opt.gpu >= (int)n) die("--gpu %d: only %u devices found", opt.gpu, n);

    int best = -1;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        uint32_t fam = 0;
        vkGetPhysicalDeviceProperties(list[i], &p);
        const char *problem = device_problem(list[i], &fam);
        printf("GPU %u: %s%s%s\n", i, p.deviceName, problem ? " - unusable: " : "", problem ? problem : "");
        if (problem || (opt.gpu >= 0 && opt.gpu != (int)i)) continue;
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? 3
                    : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        if (score > best) best = score, phys = list[i], qfam = fam;
    }
    if (best < 0) die("no usable GPU: this demo needs VK_KHR_ray_tracing_pipeline");

    as_props.pNext = NULL;
    rt_props.pNext = &as_props;
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &rt_props};
    vkGetPhysicalDeviceProperties2(phys, &p2);
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    printf("Using: %s\n", p2.properties.deviceName);

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, .rayTracingPipeline = VK_TRUE};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, .pNext = &rt, .accelerationStructure = VK_TRUE};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, .pNext = &as, .bufferDeviceAddress = VK_TRUE};
    VK(vkCreateDevice(phys, &(VkDeviceCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &bda,
        .pEnabledFeatures = &(VkPhysicalDeviceFeatures){.shaderStorageImageArrayDynamicIndexing = VK_TRUE,
                                                        .shaderStorageImageExtendedFormats = VK_TRUE},
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &(float){1.0f}},
        .enabledExtensionCount = COUNT(dev_exts) - (window ? 0 : 1),
        .ppEnabledExtensionNames = dev_exts}, NULL, &dev));
    vkGetDeviceQueue(dev, qfam, 0, &queue);
#define X(f) if (!(p_##f = (PFN_##f)vkGetDeviceProcAddr(dev, #f))) die("cannot load " #f);
    RT_FUNCS(X)
#undef X
    VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = qfam}, NULL, &pool));
}

// ---------------------------------------------------------------- helpers

static uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & want) == want) return i;
    die("no suitable memory type");
    return 0;
}

static Buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
    Buffer b = {0};
    VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT}, NULL, &b.buf));
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(dev, b.buf, &r);
    VkMemoryPropertyFlags want = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &(VkMemoryAllocateFlagsInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                              .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT},
        .allocationSize = r.size, .memoryTypeIndex = memory_type(r.memoryTypeBits, want)}, NULL, &b.mem));
    VK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (host) VK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    b.addr = vkGetBufferDeviceAddress(dev, &(VkBufferDeviceAddressInfo){
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b.buf});
    return b;
}

static void destroy_buffer(Buffer *b) {
    vkDestroyBuffer(dev, b->buf, NULL);
    vkFreeMemory(dev, b->mem, NULL);
    *b = (Buffer){0};
}

static VkCommandBuffer alloc_cmd(void) {
    VkCommandBuffer c;
    VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &c));
    return c;
}

static void begin_cmd(VkCommandBuffer c) {
    VK(vkBeginCommandBuffer(c, &(VkCommandBufferBeginInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}));
}

static VkCommandBuffer begin_once(void) {
    VkCommandBuffer c = alloc_cmd();
    begin_cmd(c);
    return c;
}

static void submit_once(VkCommandBuffer c) {
    VK(vkEndCommandBuffer(c));
    VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c}, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(queue));
    vkFreeCommandBuffers(dev, pool, 1, &c);
}

static void memory_barrier(VkCommandBuffer c, VkPipelineStageFlags ss, VkAccessFlags sa, VkPipelineStageFlags ds, VkAccessFlags da) {
    vkCmdPipelineBarrier(c, ss, ds, 0, 1, &(VkMemoryBarrier){
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = sa, .dstAccessMask = da}, 0, NULL, 0, NULL);
}

static void image_barrier(VkCommandBuffer c, VkImage img, VkImageLayout from, VkImageLayout to,
                          VkPipelineStageFlags ss, VkAccessFlags sa, VkPipelineStageFlags ds, VkAccessFlags da) {
    vkCmdPipelineBarrier(c, ss, ds, 0, 0, NULL, 0, NULL, 1, &(VkImageMemoryBarrier){
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = sa, .dstAccessMask = da,
        .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS}});
}

static Image create_image_sized(VkFormat fmt, VkImageUsageFlags usage, uint32_t layers, uint32_t w, uint32_t h) { // 0 layers: not an array
    Image im;
    VK(vkCreateImage(dev, &(VkImageCreateInfo){
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
        .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = layers ? layers : 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage}, NULL, &im.img));
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(dev, im.img, &r);
    VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size,
        .memoryTypeIndex = memory_type(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)}, NULL, &im.mem));
    VK(vkBindImageMemory(dev, im.img, im.mem, 0));
    VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im.img, .viewType = layers ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS}}, NULL, &im.view));
    return im;
}

static Image create_image(VkFormat fmt, VkImageUsageFlags usage, uint32_t layers) {
    return create_image_sized(fmt, usage, layers, W, H);
}

static void destroy_image(Image *im) {
    vkDestroyImageView(dev, im->view, NULL);
    vkDestroyImage(dev, im->img, NULL);
    vkFreeMemory(dev, im->mem, NULL);
    *im = (Image){0};
}

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// ---------------------------------------------------------------- acceleration structures

static Accel build_accel(VkCommandBuffer c, VkAccelerationStructureTypeKHR type,
                         const VkAccelerationStructureGeometryKHR *geo, uint32_t count) {
    Accel a;
    VkAccelerationStructureBuildGeometryInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, .type = type,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR, .geometryCount = 1, .pGeometries = geo};
    VkAccelerationStructureBuildSizesInfoKHR sz = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    p_vkGetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sz);

    uint32_t align = as_props.minAccelerationStructureScratchOffsetAlignment;
    a.buf = create_buffer(sz.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false);
    a.scratch = create_buffer(sz.buildScratchSize + align, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    VK(p_vkCreateAccelerationStructureKHR(dev, &(VkAccelerationStructureCreateInfoKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = a.buf.buf, .size = sz.accelerationStructureSize, .type = type}, NULL, &a.as));

    info.dstAccelerationStructure = a.as;
    info.scratchData.deviceAddress = align_up(a.scratch.addr, align);
    const VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count}, *ranges = &range;
    p_vkCmdBuildAccelerationStructuresKHR(c, 1, &info, &ranges);
    return a;
}

static void create_scene(void) {
    const VkBufferUsageFlags as_input = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    prim_buf = create_buffer(sizeof scene, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
    memcpy(prim_buf.map, scene, sizeof scene);
    aabb_buf = create_buffer(COUNT(scene) * sizeof(VkAabbPositionsKHR), as_input, true);
    for (uint32_t i = 0; i < COUNT(scene); i++) ((VkAabbPositionsKHR *)aabb_buf.map)[i] = prim_bounds(&scene[i]);
    inst_buf = create_buffer(sizeof(VkAccelerationStructureInstanceKHR), as_input, true);

    VkCommandBuffer c = begin_once();
    blas = build_accel(c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, &(VkAccelerationStructureGeometryKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.aabbs = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                           .data.deviceAddress = aabb_buf.addr, .stride = sizeof(VkAabbPositionsKHR)}}, COUNT(scene));

    *(VkAccelerationStructureInstanceKHR *)inst_buf.map = (VkAccelerationStructureInstanceKHR){
        .transform = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}}, .mask = 0xff,
        .accelerationStructureReference = p_vkGetAccelerationStructureDeviceAddressKHR(dev,
            &(VkAccelerationStructureDeviceAddressInfoKHR){
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
                .accelerationStructure = blas.as})};

    memory_barrier(c, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    tlas = build_accel(c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &(VkAccelerationStructureGeometryKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR, .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                               .data.deviceAddress = inst_buf.addr}}, 1);
    memory_barrier(c, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    submit_once(c);

    destroy_buffer(&blas.scratch);
    destroy_buffer(&tlas.scratch);
    destroy_buffer(&aabb_buf);
    destroy_buffer(&inst_buf);
}

// ---------------------------------------------------------------- pipeline

static VkShaderModule load_shader(const char *name) {
    // The compiled shaders sit next to the executable.
    char path[4096];
    ssize_t len = readlink("/proc/self/exe", path, sizeof path - 64);
    if (len < 0) die("cannot locate the executable");
    path[len] = 0;
    snprintf(strrchr(path, '/') + 1, 64, "%s.spv", name);

    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open %s (run make)", path);
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    uint32_t *code = malloc(size > 0 ? (size_t)size : 1);
    if (size <= 0 || !code || fread(code, 1, (size_t)size, f) != (size_t)size) die("cannot read %s", path);
    fclose(f);
    VkShaderModule m;
    VK(vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = (size_t)size, .pCode = code}, NULL, &m));
    free(code);
    return m;
}

static VkPipeline create_compute(const char *name) {
    VkShaderModule m = load_shader(name);
    VkPipeline p;
    VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pipe_layout,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}}, NULL, &p));
    vkDestroyShaderModule(dev, m, NULL);
    return p;
}

static void create_pipeline(void) {
    const VkShaderStageFlags rgen = VK_SHADER_STAGE_RAYGEN_BIT_KHR, comp = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutBinding b[21] = {
        [0] = {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, rgen, NULL},
        [3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, rgen | VK_SHADER_STAGE_INTERSECTION_BIT_KHR, NULL},
        [4] = {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, rgen | comp, NULL},
        [19] = {19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, BLOOM_LEVELS, comp, NULL},
        [20] = {20, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, rgen | comp, NULL},
    };
    for (uint32_t i = 0; i < COUNT(b); i++) // all others are images, see shaders/frame.glsl
        if (!b[i].descriptorCount) b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, rgen | comp, NULL};
    VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = COUNT(b), .pBindings = b}, NULL, &set_layout));
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * (COUNT(b) - 5 + BLOOM_LEVELS)},
                                    {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
                                    {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}};
    VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2,
        .poolSizeCount = COUNT(sizes), .pPoolSizes = sizes}, NULL, &desc_pool));
    VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = desc_pool,
        .descriptorSetCount = 2, .pSetLayouts = (VkDescriptorSetLayout[]){set_layout, set_layout}}, desc_sets));
    frame_buf = create_buffer(sizeof(Frame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    for (int i = 0; i < 2; i++)
        vkUpdateDescriptorSets(dev, 3, (VkWriteDescriptorSet[]){
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
             .pNext = &(VkWriteDescriptorSetAccelerationStructureKHR){
                 .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
                 .accelerationStructureCount = 1, .pAccelerationStructures = &tlas.as},
             .dstSet = desc_sets[i], .dstBinding = 0, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = desc_sets[i], .dstBinding = 3, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             .pBufferInfo = &(VkDescriptorBufferInfo){prim_buf.buf, 0, VK_WHOLE_SIZE}},
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = desc_sets[i], .dstBinding = 4, .descriptorCount = 1,
             .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
             .pBufferInfo = &(VkDescriptorBufferInfo){frame_buf.buf, 0, VK_WHOLE_SIZE}}}, 0, NULL);
    VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){comp, 0, 2 * sizeof(int32_t)}}, NULL, &pipe_layout));
    temporal_pipe = create_compute("temporal.comp");
    atrous_pipe = create_compute("atrous.comp");
    taa_pipe = create_compute("taa.comp");
    compose_pipe = create_compute("compose.comp");
    bloom_pipe = create_compute("bloom.comp");
    post_pipe = create_compute("post.comp");

    static const struct { const char *name; VkShaderStageFlagBits stage; } files[] = {
        {"trace.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR},
        {"trace.rmiss", VK_SHADER_STAGE_MISS_BIT_KHR},
        {"shadow.rmiss", VK_SHADER_STAGE_MISS_BIT_KHR},
        {"trace.rchit", VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR},
        {"trace.rint", VK_SHADER_STAGE_INTERSECTION_BIT_KHR},
    };
    VkPipelineShaderStageCreateInfo stages[COUNT(files)];
    for (uint32_t i = 0; i < COUNT(files); i++)
        stages[i] = (VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = files[i].stage, .module = load_shader(files[i].name), .pName = "main"};

    // Groups: 0 raygen, 1 path miss, 2 shadow miss, 3 procedural hit.
    enum { GROUPS = 4 };
    VkRayTracingShaderGroupCreateInfoKHR groups[GROUPS];
    for (uint32_t i = 0; i < GROUPS; i++)
        groups[i] = (VkRayTracingShaderGroupCreateInfoKHR){
            .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
            .type = i == 3 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
            .generalShader = i == 3 ? VK_SHADER_UNUSED_KHR : i,
            .closestHitShader = i == 3 ? 3 : VK_SHADER_UNUSED_KHR,
            .anyHitShader = VK_SHADER_UNUSED_KHR,
            .intersectionShader = i == 3 ? 4 : VK_SHADER_UNUSED_KHR};
    VK(p_vkCreateRayTracingPipelinesKHR(dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &(VkRayTracingPipelineCreateInfoKHR){
        .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
        .stageCount = COUNT(stages), .pStages = stages, .groupCount = GROUPS, .pGroups = groups,
        .maxPipelineRayRecursionDepth = 1, .layout = pipe_layout}, NULL, &pipeline));
    for (uint32_t i = 0; i < COUNT(stages); i++) vkDestroyShaderModule(dev, stages[i].module, NULL);

    // Shader binding table: raygen | miss, miss | hit, each region aligned to the group base alignment.
    const uint32_t hs = rt_props.shaderGroupHandleSize, base = rt_props.shaderGroupBaseAlignment;
    const uint32_t stride = (uint32_t)align_up(hs, rt_props.shaderGroupHandleAlignment);
    const uint32_t rgen_size = (uint32_t)align_up(stride, base), miss_size = (uint32_t)align_up(2 * stride, base);
    uint8_t *handles = malloc((size_t)hs * GROUPS);
    VK(p_vkGetRayTracingShaderGroupHandlesKHR(dev, pipeline, 0, GROUPS, (size_t)hs * GROUPS, handles));
    sbt_buf = create_buffer(rgen_size + miss_size + stride + base, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, true);
    VkDeviceAddress start = align_up(sbt_buf.addr, base);
    uint8_t *dst = (uint8_t *)sbt_buf.map + (start - sbt_buf.addr);
    memcpy(dst, handles, hs);
    memcpy(dst + rgen_size, handles + hs, hs);
    memcpy(dst + rgen_size + stride, handles + 2 * hs, hs);
    memcpy(dst + rgen_size + miss_size, handles + 3 * hs, hs);
    free(handles);
    sbt_rgen = (VkStridedDeviceAddressRegionKHR){start, rgen_size, rgen_size}; // size must equal stride
    sbt_miss = (VkStridedDeviceAddressRegionKHR){start + rgen_size, stride, 2 * stride};
    sbt_hit = (VkStridedDeviceAddressRegionKHR){start + rgen_size + miss_size, stride, stride};
}

// ---------------------------------------------------------------- size-dependent resources

static uint32_t bloom_size(uint32_t full, int level) { return (full + (2u << level) - 1) >> (level + 1); } // rounded up

static void create_targets(void) {
    accum_img = create_image(VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, 0);
    out_img = create_image(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0);
    Image *half[] = {&noisy_img, &albedo_img, &filter_img[0], &filter_img[1],
                     &hist_img[0], &hist_img[1], &moment_img[0], &moment_img[1]};
    for (uint32_t i = 0; i < COUNT(half); i++) *half[i] = create_image(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, LAYERS);
    for (int i = 0; i < 2; i++) gbuf_img[i] = create_image(VK_FORMAT_R32G32_UINT, VK_IMAGE_USAGE_STORAGE_BIT, LAYERS);
    for (int i = 0; i < 2; i++) taa_img[i] = create_image(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, 0);
    hdr_img = create_image(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, 0);
    for (int i = 0; i < BLOOM_LEVELS; i++)
        bloom_img[i] = create_image_sized(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, 0, bloom_size(W, i), bloom_size(H, i));
    motion_img = create_image(VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT, LAYERS);
    history_valid = false;
    const VkDeviceSize tile_bytes = 16 + 8 * (VkDeviceSize)((W + 7) / 8) * ((H + 7) / 8); // see Tiles in shaders/frame.glsl
    tile_buf = create_buffer(tile_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);

    VkCommandBuffer c = begin_once();
    vkCmdFillBuffer(c, tile_buf.buf, 0, VK_WHOLE_SIZE, 0);
    for (int s = 0; s < 2; s++) {
        const struct { uint32_t binding; const Image *img; } bind[] = {
            {1, &accum_img}, {2, &out_img}, {5, &noisy_img}, {6, &albedo_img},
            {7, &gbuf_img[s]}, {8, &gbuf_img[!s]}, {9, &hist_img[s]}, {10, &hist_img[!s]},
            {11, &moment_img[s]}, {12, &moment_img[!s]}, {13, &filter_img[0]}, {14, &filter_img[1]}, {15, &motion_img},
            {16, &taa_img[s]}, {17, &taa_img[!s]}, {18, &hdr_img}};
        for (uint32_t i = 0; i < COUNT(bind); i++) {
            if (s == 0) // set 0 already covers every image
                image_barrier(c, bind[i].img->img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = desc_sets[s], .dstBinding = bind[i].binding,
                .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo = &(VkDescriptorImageInfo){VK_NULL_HANDLE, bind[i].img->view, VK_IMAGE_LAYOUT_GENERAL}}, 0, NULL);
        }
        vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = desc_sets[s], .dstBinding = 20,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &(VkDescriptorBufferInfo){tile_buf.buf, 0, VK_WHOLE_SIZE}}, 0, NULL);
        for (uint32_t i = 0; i < BLOOM_LEVELS; i++) {
            if (s == 0)
                image_barrier(c, bloom_img[i].img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = desc_sets[s], .dstBinding = 19, .dstArrayElement = i,
                .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo = &(VkDescriptorImageInfo){VK_NULL_HANDLE, bloom_img[i].view, VK_IMAGE_LAYOUT_GENERAL}}, 0, NULL);
        }
    }
    submit_once(c);
}

static VkSemaphore create_semaphore(void) {
    VkSemaphore s;
    VK(vkCreateSemaphore(dev, &(VkSemaphoreCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO}, NULL, &s));
    return s;
}

static void destroy_targets(void) {
    destroy_image(&accum_img);
    destroy_image(&out_img);
    destroy_image(&noisy_img);
    destroy_image(&albedo_img);
    destroy_image(&motion_img);
    destroy_image(&hdr_img);
    destroy_buffer(&tile_buf);
    for (int i = 0; i < BLOOM_LEVELS; i++) destroy_image(&bloom_img[i]);
    for (int i = 0; i < 2; i++) {
        destroy_image(&filter_img[i]);
        destroy_image(&gbuf_img[i]);
        destroy_image(&hist_img[i]);
        destroy_image(&moment_img[i]);
        destroy_image(&taa_img[i]);
    }
    for (uint32_t i = 0; i < swap_count; i++) vkDestroySemaphore(dev, render_done[i], NULL);
    swap_count = 0;
}

// (Re)creates the swapchain and render targets. Returns false if the window was closed while minimised.
static bool recreate_swapchain(void) {
    int fw = 0, fh = 0;
    glfwGetFramebufferSize(window, &fw, &fh);
    while (fw == 0 || fh == 0) {
        if (glfwWindowShouldClose(window)) return false;
        glfwWaitEvents();
        glfwGetFramebufferSize(window, &fw, &fh);
    }
    vkDeviceWaitIdle(dev);
    destroy_targets();

    VkSurfaceCapabilitiesKHR caps;
    VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps));
    VkExtent2D ext = caps.currentExtent;
    if (ext.width == UINT32_MAX) { // Wayland: the client chooses
        ext.width = (uint32_t)fw, ext.height = (uint32_t)fh;
        if (ext.width < caps.minImageExtent.width) ext.width = caps.minImageExtent.width;
        if (ext.width > caps.maxImageExtent.width) ext.width = caps.maxImageExtent.width;
        if (ext.height < caps.minImageExtent.height) ext.height = caps.minImageExtent.height;
        if (ext.height > caps.maxImageExtent.height) ext.height = caps.maxImageExtent.height;
    }
    W = ext.width, H = ext.height;

    // The shader already applies the sRGB curve, so a UNORM format is required.
    VkSurfaceFormatKHR fmts[64], fmt = {0};
    uint32_t n = COUNT(fmts);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &n, fmts);
    for (uint32_t i = 0; i < n && !fmt.format; i++)
        if ((fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM || fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM) &&
            fmts[i].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) fmt = fmts[i];
    if (!fmt.format) die("the window surface offers no 8-bit UNORM format");

    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR, modes[16];
    n = COUNT(modes);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &n, modes);
    for (uint32_t i = 0; i < n && !opt.vsync; i++) {
        if (modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) mode = modes[i];
        if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR && mode == VK_PRESENT_MODE_FIFO_KHR) mode = modes[i];
    }

    uint32_t want = caps.minImageCount + 1;
    if (caps.maxImageCount && want > caps.maxImageCount) want = caps.maxImageCount;
    VkCompositeAlphaFlagBitsKHR alpha = caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                            ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    VkSwapchainKHR old = swapchain;
    VK(vkCreateSwapchainKHR(dev, &(VkSwapchainCreateInfoKHR){
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, .surface = surface, .minImageCount = want,
        .imageFormat = fmt.format, .imageColorSpace = fmt.colorSpace, .imageExtent = ext, .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT, .preTransform = caps.currentTransform,
        .compositeAlpha = alpha, .presentMode = mode, .clipped = VK_TRUE, .oldSwapchain = old}, NULL, &swapchain));
    vkDestroySwapchainKHR(dev, old, NULL);
    VK(vkGetSwapchainImagesKHR(dev, swapchain, &swap_count, NULL));
    if (swap_count > MAX_SWAP_IMAGES) die("too many swapchain images");
    VK(vkGetSwapchainImagesKHR(dev, swapchain, &swap_count, swap_images));
    for (uint32_t i = 0; i < swap_count; i++) render_done[i] = create_semaphore();
    create_targets();
    return true;
}

// ---------------------------------------------------------------- camera

static struct { float pos[3], yaw, pitch; } cam = {{0.0f, 2.3f, 8.2f}, 0.0f, -0.14f};
static float exposure = 1.0f;

static void cam_axes(float f[3], float r[3], float u[3]) {
    float cy = cosf(cam.yaw), sy = sinf(cam.yaw), cp = cosf(cam.pitch), sp = sinf(cam.pitch);
    f[0] = sy * cp,  f[1] = sp, f[2] = -cy * cp;
    r[0] = cy,       r[1] = 0,  r[2] = sy;
    u[0] = -sy * sp, u[1] = cp, u[2] = cy * sp;
}

static View current_view(void) {
    View v = {0};
    float t = tanf(0.5f * 45.0f * 3.14159265f / 180.0f);
    memcpy(v.pos, cam.pos, sizeof cam.pos);
    v.pos[3] = exposure;
    cam_axes(v.forward, v.right, v.up);
    for (int i = 0; i < 3; i++) {
        v.right[i] *= t * (float)W / (float)H;
        v.up[i] *= t;
    }
    return v;
}

static bool same_camera(const View *a, const View *b) { // ignores exposure
    return !memcmp(a->pos, b->pos, 3 * sizeof(float)) && !memcmp(a->right, b->right, sizeof *a - sizeof a->pos);
}

static bool key(int k) { return glfwGetKey(window, k) == GLFW_PRESS; }

static bool update_camera(float dt) { // returns true if the view changed
    static bool looking;
    static double lx, ly;
    bool changed = false;
    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) {
        double x, y;
        if (!looking) glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        glfwGetCursorPos(window, &x, &y);
        if (looking && (x != lx || y != ly)) {
            cam.yaw += (float)(x - lx) * 0.0025f;
            cam.pitch = fminf(1.55f, fmaxf(-1.55f, cam.pitch - (float)(y - ly) * 0.0025f));
            changed = true;
        }
        lx = x, ly = y, looking = true;
    } else if (looking) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        looking = false;
    }
    float f[3], r[3], u[3];
    cam_axes(f, r, u);
    float mf = (float)(key(GLFW_KEY_W) - key(GLFW_KEY_S));
    float mr = (float)(key(GLFW_KEY_D) - key(GLFW_KEY_A));
    float mu = (float)(key(GLFW_KEY_E) - key(GLFW_KEY_Q));
    if (mf != 0 || mr != 0 || mu != 0) {
        float s = dt * (key(GLFW_KEY_LEFT_SHIFT) ? 9.0f : 3.0f);
        for (int i = 0; i < 3; i++) cam.pos[i] += s * (mf * f[i] + mr * r[i] + (i == 1 ? mu : 0));
        changed = true;
    }
    return changed;
}

// ---------------------------------------------------------------- rendering

static void pass_barrier(VkCommandBuffer c) {
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR |
                                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    memory_barrier(c, stages, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, stages,
                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}

static void record_compute(VkCommandBuffer c, VkPipeline p) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdDispatch(c, (W + 7) / 8, (H + 7) / 8, 1);
    pass_barrier(c);
}

static void record_layers(VkCommandBuffer c, VkPipeline p, int32_t iteration) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    for (int32_t layer = 0; layer < LAYERS; layer++) { // independent, so no barrier in between
        vkCmdPushConstants(c, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(int32_t), (int32_t[]){iteration, layer});
        if (layer == 0) vkCmdDispatch(c, (W + 7) / 8, (H + 7) / 8, 1);
        else vkCmdDispatchIndirect(c, tile_buf.buf, 0); // only where there is glass
    }
    pass_barrier(c);
}

static void record_bloom(VkCommandBuffer c) {
    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_pipe);
    for (int i = 0; i < 2 * BLOOM_LEVELS - 1; i++) { // down to the smallest level, then up again
        bool up = i >= BLOOM_LEVELS;
        int32_t level = up ? 2 * BLOOM_LEVELS - 2 - i : i;
        vkCmdPushConstants(c, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(int32_t), (int32_t[]){level, up});
        vkCmdDispatch(c, (bloom_size(W, level) + 7) / 8, (bloom_size(H, level) + 7) / 8, 1);
        pass_barrier(c);
    }
}

static float halton(uint32_t i, uint32_t base) { // evenly spread values in 0..1
    float f = 1.0f, r = 0.0f;
    for (; i; i /= base) {
        f /= (float)base;
        r += f * (float)(i % base);
    }
    return r;
}

// Traces, optionally denoises, and leaves the finished picture in out_img.
static void record_frame(VkCommandBuffer c, uint32_t accumulated, uint32_t spp, uint32_t seed, bool denoise) {
    denoise = denoise && spp > 0 && accumulated < DENOISE_SAMPLES;
    Frame f = {.view = current_view(), .prev = history_view, .accumulated = accumulated, .spp = spp, .seed = seed,
               .light_count = LIGHT_COUNT, .denoise = denoise, .history_valid = history_valid,
               .post = post_enabled ? opt.post : 0};
    static uint32_t stamp;
    f.tile_stamp = ++stamp;
    if (denoise && opt.taa) {
        f.taa = 1;
        f.taa_valid = history_valid && taa_valid;
        f.jitter[0] = halton(seed % 256 + 1, 2) - 0.5f;
        f.jitter[1] = halton(seed % 256 + 1, 3) - 0.5f;
    }
    memcpy(f.prev_jitter, history_jitter, sizeof history_jitter);
    f.same_view = same_camera(&f.view, &f.prev);

    pass_barrier(c); // wait for the previous frame
    vkCmdUpdateBuffer(c, frame_buf.buf, 0, sizeof f, &f);
    vkCmdUpdateBuffer(c, tile_buf.buf, 0, 16, (uint32_t[4]){TILE_ROW, 0, 1, 0}); // empty tile list
    pass_barrier(c);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe_layout, 0, 1, &desc_sets[parity], 0, NULL);
    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_sets[parity], 0, NULL);
    if (spp) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
        p_vkCmdTraceRaysKHR(c, &sbt_rgen, &sbt_miss, &sbt_hit, &sbt_call, W, H, 1);
        pass_barrier(c);
    }
    if (denoise) {
        record_layers(c, temporal_pipe, 0);
        for (int32_t i = 0; i < ATROUS_PASSES; i++) record_layers(c, atrous_pipe, i);
        if (f.taa) record_compute(c, taa_pipe);
        history_view = f.view;
        memcpy(history_jitter, f.jitter, sizeof history_jitter);
        taa_valid = f.taa;
        history_valid = true;
        parity = !parity;
    }
    record_compute(c, compose_pipe);
    if (f.post & 1) record_bloom(c);
    if (f.post) record_compute(c, post_pipe);
}

static bool save_ppm(const char *path) {
    vkDeviceWaitIdle(dev);
    Buffer b = create_buffer((VkDeviceSize)W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    VkCommandBuffer c = begin_once();
    vkCmdCopyImageToBuffer(c, out_img.img, VK_IMAGE_LAYOUT_GENERAL, b.buf, 1, &(VkBufferImageCopy){
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}});
    memory_barrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    submit_once(c);

    size_t n = (size_t)W * H;
    uint8_t *rgba = malloc(n * 4), *rgb = malloc(n * 3);
    bool ok = false;
    if (rgba && rgb) {
        memcpy(rgba, b.map, n * 4); // mapped memory may be uncached, so copy it in one go
        for (size_t i = 0; i < n; i++) memcpy(rgb + i * 3, rgba + i * 4, 3);
        FILE *f = fopen(path, "wb");
        if (f) {
            fprintf(f, "P6\n%u %u\n255\n", W, H);
            ok = fwrite(rgb, 3, n, f) == n;
            ok = fclose(f) == 0 && ok;
        }
    }
    free(rgba);
    free(rgb);
    destroy_buffer(&b);
    if (ok) printf("Saved %s\n", path);
    else fprintf(stderr, "Could not write %s\n", path);
    return ok;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static bool run_offscreen(void) {
    W = (uint32_t)opt.width, H = (uint32_t)opt.height;
    create_targets();
    if (opt.motion) { // slide sideways at walking speed, ending at the default camera position
        const float step = 3.0f / 60.0f, end = cam.pos[0];
        for (int i = 0; i < opt.motion; i++) {
            cam.pos[0] = end - step * (float)(opt.motion - 1 - i);
            VkCommandBuffer c = begin_once();
            record_frame(c, 0, opt.spp ? opt.spp : 2, (uint32_t)i, opt.denoise);
            submit_once(c);
        }
        return save_ppm(opt.screenshot);
    }
    uint32_t total = opt.spp ? opt.spp : 512;
    double t0 = now();
    for (uint32_t done = 0, seed = 0; done < total; seed++) {
        uint32_t spp = total - done < 8 ? total - done : 8; // short submissions keep the desktop responsive
        VkCommandBuffer c = begin_once();
        record_frame(c, done, spp, seed, false);
        submit_once(c);
        done += spp;
    }
    double dt = now() - t0;
    printf("%ux%u, %u samples per pixel in %.2f s (%.0f M paths/s)\n", W, H, total, dt, (double)W * H * total / dt * 1e-6);
    return save_ppm(opt.screenshot);
}

static uint32_t samples_done, spp_per_frame;
static bool resized, want_shot;

static void on_resize(GLFWwindow *w, int x, int y) { (void)w, (void)x, (void)y; resized = true; }

static void on_key(GLFWwindow *w, int k, int scancode, int action, int mods) {
    (void)scancode, (void)mods;
    if (action == GLFW_RELEASE) return;
    if (action == GLFW_PRESS && k >= GLFW_KEY_1 && k < GLFW_KEY_1 + (int)COUNT(post_names)) {
        opt.post ^= 1u << (k - GLFW_KEY_1);
        post_enabled = true;
        printf("Postprocessing:");
        for (uint32_t i = 0; i < COUNT(post_names); i++) printf(" %s %s%s", post_names[i], opt.post >> i & 1 ? "on" : "off", i + 1 < COUNT(post_names) ? "," : "\n");
        fflush(stdout);
    }
    switch (k) {
    case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
    case GLFW_KEY_R: samples_done = 0; history_valid = false; break;
    case GLFW_KEY_N: if (action == GLFW_PRESS) opt.denoise = !opt.denoise; break;
    case GLFW_KEY_P: if (action == GLFW_PRESS) post_enabled = !post_enabled; break;
    case GLFW_KEY_T: if (action == GLFW_PRESS) opt.taa = !opt.taa; break;
    case GLFW_KEY_F12: want_shot = true; break;
    case GLFW_KEY_EQUAL: case GLFW_KEY_KP_ADD: if (spp_per_frame < 64) spp_per_frame *= 2; break;
    case GLFW_KEY_MINUS: case GLFW_KEY_KP_SUBTRACT: if (spp_per_frame > 1) spp_per_frame /= 2; break;
    case GLFW_KEY_RIGHT_BRACKET: exposure *= 1.1f; break;
    case GLFW_KEY_LEFT_BRACKET: exposure /= 1.1f; break;
    }
}

static void run_window(void) {
    glfwSetKeyCallback(window, on_key);
    glfwSetFramebufferSizeCallback(window, on_resize);
    spp_per_frame = opt.spp ? opt.spp : 2;
    if (spp_per_frame > 64) spp_per_frame = 64;
    for (int i = 0; i < FRAMES; i++) {
        frames[i].cmd = alloc_cmd();
        frames[i].acquired = create_semaphore();
        VK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                                                   .flags = VK_FENCE_CREATE_SIGNALED_BIT}, NULL, &frames[i].fence));
    }
    if (!recreate_swapchain()) return;

    uint32_t frame = 0, title_frames = 0;
    double start = now(), last = start, title_time = start;
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        double t = now();
        if (update_camera((float)fmin(t - last, 0.1))) samples_done = 0;
        last = t;

        if (resized) {
            resized = false;
            samples_done = 0;
            if (!recreate_swapchain()) break;
        }
        VK(vkWaitForFences(dev, 1, &frames[frame % FRAMES].fence, VK_TRUE, UINT64_MAX));
        uint32_t idx;
        VkSemaphore acquired = frames[frame % FRAMES].acquired;
        VkResult r = vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acquired, VK_NULL_HANDLE, &idx);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            resized = true;
            continue;
        }
        VK(r);
        VK(vkResetFences(dev, 1, &frames[frame % FRAMES].fence));

        uint32_t spp = samples_done < MAX_ACCUM ? spp_per_frame : 0;
        VkCommandBuffer c = frames[frame % FRAMES].cmd;
        begin_cmd(c);
        record_frame(c, samples_done, spp, frame, opt.denoise);
        samples_done += spp;
        image_barrier(c, swap_images[idx], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkImageBlit blit = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                            .srcOffsets = {{0, 0, 0}, {(int32_t)W, (int32_t)H, 1}},
                            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                            .dstOffsets = {{0, 0, 0}, {(int32_t)W, (int32_t)H, 1}}};
        vkCmdBlitImage(c, out_img.img, VK_IMAGE_LAYOUT_GENERAL, swap_images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &blit, VK_FILTER_NEAREST);
        image_barrier(c, swap_images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
        VK(vkEndCommandBuffer(c));
        VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &acquired,
            .pWaitDstStageMask = &(VkPipelineStageFlags){VK_PIPELINE_STAGE_TRANSFER_BIT},
            .commandBufferCount = 1, .pCommandBuffers = &c,
            .signalSemaphoreCount = 1, .pSignalSemaphores = &render_done[idx]}, frames[frame % FRAMES].fence));
        r = vkQueuePresentKHR(queue, &(VkPresentInfoKHR){
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1, .pWaitSemaphores = &render_done[idx],
            .swapchainCount = 1, .pSwapchains = &swapchain, .pImageIndices = &idx});
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) resized = true;
        else VK(r);
        frame++;
        title_frames++;

        if (want_shot) {
            char name[64];
            time_t tt = time(NULL);
            strftime(name, sizeof name, "screenshot_%Y%m%d_%H%M%S.ppm", localtime(&tt));
            save_ppm(name);
            want_shot = false;
        }
        t = now();
        if (t - title_time >= 0.5) {
            char title[160];
            snprintf(title, sizeof title, "Vulkan path tracer | %.0f FPS | %u samples | %u per frame | denoiser %s, TAA %s, post %s | exposure %.2f",
                     title_frames / (t - title_time), samples_done, spp_per_frame,
                     opt.denoise ? "on" : "off", opt.denoise && opt.taa ? "on" : "off",
                     post_enabled && opt.post ? "on" : "off", exposure);
            glfwSetWindowTitle(window, title);
            title_time = t;
            title_frames = 0;
        }
        if (opt.max_frames && frame >= (uint32_t)opt.max_frames) break;
    }
    vkDeviceWaitIdle(dev);
    printf("%u frames at %ux%u, average %.1f FPS\n", frame, W, H, frame / (now() - start));
}

static void cleanup(void) {
    vkDeviceWaitIdle(dev);
    destroy_targets();
    if (swapchain) vkDestroySwapchainKHR(dev, swapchain, NULL);
    for (int i = 0; i < FRAMES; i++) {
        vkDestroySemaphore(dev, frames[i].acquired, NULL);
        vkDestroyFence(dev, frames[i].fence, NULL);
    }
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipeline(dev, temporal_pipe, NULL);
    vkDestroyPipeline(dev, atrous_pipe, NULL);
    vkDestroyPipeline(dev, taa_pipe, NULL);
    vkDestroyPipeline(dev, compose_pipe, NULL);
    vkDestroyPipeline(dev, bloom_pipe, NULL);
    vkDestroyPipeline(dev, post_pipe, NULL);
    vkDestroyPipelineLayout(dev, pipe_layout, NULL);
    vkDestroyDescriptorPool(dev, desc_pool, NULL);
    vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
    p_vkDestroyAccelerationStructureKHR(dev, tlas.as, NULL);
    p_vkDestroyAccelerationStructureKHR(dev, blas.as, NULL);
    destroy_buffer(&tlas.buf);
    destroy_buffer(&blas.buf);
    destroy_buffer(&prim_buf);
    destroy_buffer(&frame_buf);
    destroy_buffer(&sbt_buf);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    if (surface) vkDestroySurfaceKHR(inst, surface, NULL);
    if (messenger)
        ((PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(inst, "vkDestroyDebugUtilsMessengerEXT"))(inst, messenger, NULL);
    vkDestroyInstance(inst, NULL);
    if (window) {
        glfwDestroyWindow(window);
        glfwTerminate();
    }
}

static void usage(FILE *f) {
    fputs("usage: raytracer [options]\n"
          "  --width N, --height N   window or image size (default 1920x1080)\n"
          "  --gpu N                 use GPU N instead of the best one\n"
          "  --spp N                 samples per frame (default 2, at most 64),\n"
          "                          or total samples with --screenshot (default 512)\n"
          "  --screenshot FILE.ppm   render without a window, save and exit\n"
          "  --motion N              with --screenshot: save the last of N frames of a\n"
          "                          moving camera (--spp is then per frame, default 2)\n"
          "  --no-denoise            start with the denoiser off (N toggles it)\n"
          "  --no-taa                start without temporal antialiasing (T toggles it)\n"
          "  --post LIST             postprocessing effects, separated by commas:\n"
          "                          bloom,sharpen,aberration,vignette,grain (default all)\n"
          "  --no-post               start without postprocessing (P toggles it)\n"
          "  --no-vsync              do not limit the frame rate\n"
          "  --frames N              exit after N frames\n"
          "  --validate              enable the Vulkan validation layer\n", f);
}

static uint32_t parse_post(const char *list) {
    uint32_t mask = 0;
    while (*list) {
        size_t len = strcspn(list, ",");
        uint32_t i = 0;
        while (i < COUNT(post_names) && (strlen(post_names[i]) != len || strncmp(post_names[i], list, len))) i++;
        if (i == COUNT(post_names)) die("--post: unknown effect \"%.*s\"", (int)len, list);
        mask |= 1u << i;
        list += len + (list[len] == ',');
    }
    return mask;
}

static int parse_int(int argc, char **argv, int *i, int min, int max) {
    const char *name = argv[*i];
    if (++*i >= argc) die("%s needs a value", name);
    char *end;
    long v = strtol(argv[*i], &end, 10);
    if (*end || end == argv[*i] || v < min || v > max) die("%s: expected a number from %d to %d", name, min, max);
    return (int)v;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--width")) opt.width = parse_int(argc, argv, &i, 1, 16384);
        else if (!strcmp(a, "--height")) opt.height = parse_int(argc, argv, &i, 1, 16384);
        else if (!strcmp(a, "--gpu")) opt.gpu = parse_int(argc, argv, &i, 0, 15);
        else if (!strcmp(a, "--spp")) opt.spp = (uint32_t)parse_int(argc, argv, &i, 1, 1000000);
        else if (!strcmp(a, "--frames")) opt.max_frames = parse_int(argc, argv, &i, 1, 1000000000);
        else if (!strcmp(a, "--motion")) opt.motion = parse_int(argc, argv, &i, 1, 100000);
        else if (!strcmp(a, "--no-denoise")) opt.denoise = false;
        else if (!strcmp(a, "--no-taa")) opt.taa = false;
        else if (!strcmp(a, "--no-post")) post_enabled = false;
        else if (!strcmp(a, "--post")) {
            if (++i >= argc) die("--post needs a list of effects");
            opt.post = parse_post(argv[i]);
        }
        else if (!strcmp(a, "--validate")) opt.validate = true;
        else if (!strcmp(a, "--no-vsync")) opt.vsync = false;
        else if (!strcmp(a, "--screenshot")) {
            if (++i >= argc) die("--screenshot needs a file name");
            opt.screenshot = argv[i];
        } else {
            bool help = !strcmp(a, "--help") || !strcmp(a, "-h");
            usage(help ? stdout : stderr);
            return help ? 0 : 1;
        }
    }

    if (opt.motion && !opt.screenshot) die("--motion needs --screenshot");
    if (opt.motion && opt.spp > 64) die("--motion allows at most 64 samples per frame");
    if (!opt.screenshot) {
        if (!glfwInit()) die("cannot initialise GLFW");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        window = glfwCreateWindow(opt.width, opt.height, "Vulkan path tracer", NULL, NULL);
        if (!window) die("cannot create a window");
    }
    create_instance();
    if (window) VK(glfwCreateWindowSurface(inst, window, NULL, &surface));
    create_device();
    create_scene();
    create_pipeline();
    bool ok = true;
    if (window) run_window();
    else ok = run_offscreen();
    cleanup();
    if (opt.validate) printf("Validation errors: %d\n", validation_errors);
    return ok && !validation_errors ? 0 : 1;
}
