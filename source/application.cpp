#include "application.hpp"

#include <imgui.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vector>
#include <cmath>
#include <iostream>
#include <fstream>
#include <cstring>
#include <string>

namespace application {

struct Vertex {
	glm::vec3 position;
    glm::vec3 color;
    glm::vec3 normal;
    glm::vec2 tex_coord;
};

struct PointLightData {
    glm::vec4 position;
    glm::vec4 color;
};

struct SpotLightData {
    glm::vec4 position;
    glm::vec4 direction;
    glm::vec4 color;
    glm::vec4 angles;
};

struct SceneUniforms {
    glm::mat4 view_projection;
    glm::mat4 shadow_projection;
    alignas(16) glm::vec3 camera_position;
    alignas(16) glm::vec3 directional_light_direction;
    alignas(16) glm::vec3 directional_light_color;
    alignas(16) glm::vec3 ambient_light;
    uint32_t point_light_count;
    uint32_t spot_light_count;
    uint32_t shadow_source_type;
};

struct ModelUniforms {
    glm::mat4 model;
    alignas(16) glm::vec3 albedo;
    alignas(16) glm::vec3 specular;
    float alpha;
    uint32_t is_unlit;
    uint32_t use_vertex_color;
};

struct PushConstants {
    uint32_t sampling_mode;
    float time;
};

struct TextureImage {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;

    void destroy() {
        auto& context = graphics::internal::context;
        if (sampler) { vkDestroySampler(context.device, sampler, nullptr); sampler = VK_NULL_HANDLE; }
        if (view) { vkDestroyImageView(context.device, view, nullptr); view = VK_NULL_HANDLE; }
        if (image) { vmaDestroyImage(context.allocator, image, allocation); image = VK_NULL_HANDLE; allocation = VK_NULL_HANDLE; }
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void* mapped_data = nullptr;

    bool create(VkDeviceSize size, VkBufferUsageFlags usage, bool map_memory = false) {
        auto& context = graphics::internal::context;

        VkBufferCreateInfo buffer_info = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };

        const VmaAllocationCreateInfo alloc_info = {
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                     (map_memory ? VMA_ALLOCATION_CREATE_MAPPED_BIT : 0u),
            .usage = VMA_MEMORY_USAGE_AUTO,
        };

        VmaAllocationInfo result_info{};
        if (vmaCreateBuffer(context.allocator, &buffer_info, &alloc_info,
            &buffer, &allocation, &result_info) != VK_SUCCESS) {
            std::cerr << "Failed to allocate Vulkan buffer\n";
            return false;
        }

        if (map_memory) {
            mapped_data = result_info.pMappedData;
        }
        return true;
    }

    void upload(const void* data, size_t size, size_t offset = 0) {
        auto& context = graphics::internal::context;
        if (mapped_data) {
            std::memcpy(static_cast<char*>(mapped_data) + offset, data, size);
        }
        else {
            void* staging = nullptr;
            vmaMapMemory(context.allocator, allocation, &staging);
            std::memcpy(static_cast<char*>(staging) + offset, data, size);
            vmaUnmapMemory(context.allocator, allocation);
        }
    }

    void destroy() {
        auto& context = graphics::internal::context;
        if (buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(context.allocator, buffer, allocation);
            buffer = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;
            mapped_data = nullptr;
        }
    }
};

constexpr size_t MAX_LIGHTS = 64;
constexpr size_t MAX_MARKERS = 64;
constexpr uint32_t SHADOW_MAP_SIZE = 2048;

std::vector<Vertex> torusVertices;
std::vector<uint32_t> torusIndices;
std::vector<Vertex> planeVertices;
std::vector<uint32_t> planeIndices;
std::vector<Vertex> cubeVertices;
std::vector<uint32_t> cubeIndices;

Buffer vertex_buffer;
Buffer index_buffer;
Buffer plane_vertex_buffer;
Buffer plane_index_buffer;
Buffer cube_vertex_buffer;
Buffer cube_index_buffer;
Buffer cone_lines_vertex_buffer;
Buffer scene_uniform_buffer;
Buffer point_lights_ssbo;
Buffer spot_lights_ssbo;
constexpr size_t MAX_MODELS = 128;
Buffer dynamic_model_uniform_buffer;
VkDeviceSize model_uniform_stride = 0;

std::vector<TextureImage> textures;
TextureImage default_black_texture;
TextureImage default_white_texture;
std::vector<VkDescriptorSet> material_descriptor_sets;

VkCommandPool one_shot_command_pool = VK_NULL_HANDLE;
VkDescriptorSetLayout scene_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;
VkPipeline lines_pipeline = VK_NULL_HANDLE;

VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_image_allocation = VK_NULL_HANDLE;
VkImageView shadow_image_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkFormat shadow_depth_format = VK_FORMAT_D32_SFLOAT;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;

float shadow_ortho_size = 7.0f;
float shadow_depth_bias_constant = 2.0f;
float shadow_depth_bias_slope = 3.5f;
int shadow_source_type = 0;
uint32_t cone_vertex_count = 0;

float camera_position[3] = { 0.0f, 2.0f, 5.0f };
float camera_target[3] = { 0.0f, 0.0f, 0.0f };
float camera_fov = 45.0f;
bool is_perspective = true;

float ambient_color[3] = { 0.1f, 0.1f, 0.12f };
float dir_light_direction[3] = { -0.5f, -1.0f, -0.5f };
float dir_light_color[3] = { 0.8f, 0.8f, 0.8f };
float dir_light_intensity = 0.5f;

struct PointLightUI {
    glm::vec3 position{ 1.8f, 1.0f, 1.0f };
    glm::vec3 color{ 1.0f, 0.6f, 0.2f };
    float intensity = 5.0f;
};

struct SpotLightUI {
    glm::vec3 position{ 0.0f, 3.5f, 0.0f };
    glm::vec3 direction{ 0.0f, -1.0f, 0.0f };
    glm::vec3 color{ 0.2f, 0.7f, 1.0f };
    float intensity = 12.0f;
    float inner_angle = 15.0f;
    float outer_angle = 30.0f;
};

std::vector<PointLightUI> point_lights;
std::vector<SpotLightUI> spot_lights;


float torus_position[3] = { -0.8f, 0.0f, 0.0f };
float torus_rotation[3] = { 0.0f, 0.0f, 0.0f };
float torus_scale[3] = { 1.0f, 1.0f, 1.0f };
float torus_albedo[3] = { 0.85f, 0.15f, 0.15f };
float torus_specular[3] = { 1.0f, 1.0f, 1.0f };
float torus_shininess = 32.0f;
bool torus_use_vertex_gradient = false;
float torus2_position[3] = { 1.4f, 0.0f, 0.0f };
float torus2_scale[3] = { 0.5f, 0.5f, 0.5f };
float torus2_albedo[3] = { 0.2f, 0.8f, 0.3f };
float torus2_specular[3] = { 0.8f, 0.8f, 0.8f };
float torus2_shininess = 16.0f;
bool torus2_use_vertex_gradient = false;

float floor_albedo[3] = { 0.6f, 0.6f, 0.65f };
float floor_specular[3] = { 0.3f, 0.3f, 0.3f };
float floor_shininess = 8.0f;

bool animate = false;
float anim_speed = 1.0f;
float anim_radius = 1.5f;
float anim_time = 0.0f;

bool show_light_visualizers = true;
int torus_texture_idx = 0;
int torus_sampling_mode = 1;
int torus2_texture_idx = 1;
int floor_texture_idx = 2;

VkCommandBuffer beginSingleTimeCommands() {
    auto& context = graphics::internal::context;
    VkCommandBufferAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = one_shot_command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(context.device, &alloc, &cmd);
    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(cmd, &begin_info);
    return cmd;
}

void endSingleTimeCommands(VkCommandBuffer cmd) {
    auto& context = graphics::internal::context;
    vkEndCommandBuffer(cmd);
    VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    VkFence fence;
    VkFenceCreateInfo f_info = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    vkCreateFence(context.device, &f_info, nullptr, &fence);
    vkQueueSubmit(context.graphics_queue, 1, &submit, fence);
    vkWaitForFences(context.device, 1, &fence, VK_TRUE, UINT64_MAX);
    vkDestroyFence(context.device, fence, nullptr);
    vkFreeCommandBuffers(context.device, one_shot_command_pool, 1, &cmd);
}

bool createGPUBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out_buffer) {
    Buffer staging;
    if (!staging.create(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)) return false;
    staging.upload(data, size);

    if (!out_buffer.create(size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false)) {
        staging.destroy();
        return false;
    }

    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkBufferCopy copy_region = { 0, 0, size };
    vkCmdCopyBuffer(cmd, staging.buffer, out_buffer.buffer, 1, &copy_region);
    endSingleTimeCommands(cmd);
    staging.destroy();
    return true;
}

bool loadBMP(const std::string& filepath, std::vector<uint8_t>& out_pixels, uint32_t& out_w, uint32_t& out_h) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) return false;

    uint8_t header[54];
    file.read(reinterpret_cast<char*>(header), 54);
    if (header[0] != 'B' || header[1] != 'M') return false;

    out_w = *reinterpret_cast<uint32_t*>(&header[18]);
    out_h = *reinterpret_cast<uint32_t*>(&header[22]);
    uint16_t bpp = *reinterpret_cast<uint16_t*>(&header[28]);
    uint32_t data_offset = *reinterpret_cast<uint32_t*>(&header[10]);

    file.seekg(data_offset);
    std::vector<uint8_t> raw(out_w * out_h * (bpp / 8));
    file.read(reinterpret_cast<char*>(raw.data()), raw.size());

    out_pixels.resize(out_w * out_h * 4);
    for (uint32_t y = 0; y < out_h; ++y) {
        for (uint32_t x = 0; x < out_w; ++x) {
            size_t src_idx = ((out_h - 1 - y) * out_w + x) * (bpp / 8);
            size_t dst_idx = (y * out_w + x) * 4;
            out_pixels[dst_idx + 0] = raw[src_idx + 2];
            out_pixels[dst_idx + 1] = raw[src_idx + 1];
            out_pixels[dst_idx + 2] = raw[src_idx + 0];
            out_pixels[dst_idx + 3] = (bpp == 32) ? raw[src_idx + 3] : 255;
        }
    }
    return true;
}

bool createTextureFromPixels(const uint8_t* pixels, uint32_t width, uint32_t height, TextureImage& out_tex) {
    auto& context = graphics::internal::context;
    VkDeviceSize img_size = width * height * 4;

    Buffer staging;
    if (!staging.create(img_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true)) return false;
    staging.upload(pixels, img_size);

    VkImageCreateInfo img_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { width, height, 1 },
        .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
    };
    VmaAllocationCreateInfo alloc_info = { .usage = VMA_MEMORY_USAGE_AUTO };
    vmaCreateImage(context.allocator, &img_info, &alloc_info, &out_tex.image, &out_tex.allocation, nullptr);

    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = out_tex.image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkBufferImageCopy region = { 0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, {0,0,0}, { width, height, 1 } };
    vkCmdCopyBufferToImage(cmd, staging.buffer, out_tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    endSingleTimeCommands(cmd);
    staging.destroy();

    VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out_tex.image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 }
    };
    vkCreateImageView(context.device, &view_info, nullptr, &out_tex.view);

    VkSamplerCreateInfo samp_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT
    };
    vkCreateSampler(context.device, &samp_info, nullptr, &out_tex.sampler);
    return true;
}

bool createShadowResources() {
    auto& context = graphics::internal::context;

    VkFormat candidates[] = { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT };
    for (VkFormat format : candidates) {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &props);
        if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            shadow_depth_format = format;
            break;
        }
    }

    VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = shadow_depth_format,
        .extent = { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo alloc_info = { .usage = VMA_MEMORY_USAGE_AUTO };
    if (vmaCreateImage(context.allocator, &image_info, &alloc_info, &shadow_image, &shadow_image_allocation, nullptr) != VK_SUCCESS)
        return false;

    VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = shadow_depth_format,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        }
    };
    if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_image_view) != VK_SUCCESS)
        return false;

    VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS)
        return false;

    return true;
}

std::vector<uint8_t> genBricks(uint32_t w, uint32_t h) {
    std::vector<uint8_t> d(w * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint32_t shift = ((y / 32) % 2 == 0) ? 0 : 32;
            bool mortar = (y % 32 < 3) || ((x + shift) % 64 < 3);
            size_t idx = (y * w + x) * 4;
            d[idx + 0] = mortar ? 190 : 185;
            d[idx + 1] = mortar ? 190 : 65;
            d[idx + 2] = mortar ? 190 : 45;
            d[idx + 3] = 255;
        }
    }
    return d;
}

std::vector<uint8_t> genNoise(uint32_t w, uint32_t h) {
    std::vector<uint8_t> d(w * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            float val = std::sin(x * 0.15f) * std::cos(y * 0.15f);
            size_t idx = (y * w + x) * 4;
            d[idx + 0] = (val > 0.45f) ? 0 : 0;
            d[idx + 1] = (val > 0.45f) ? 230 : 0;
            d[idx + 2] = (val > 0.45f) ? 255 : 0;
            d[idx + 3] = 255;
        }
    }
    return d;
}

std::vector<uint8_t> genChecker(uint32_t w, uint32_t h) {
    std::vector<uint8_t> d(w * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            bool c = ((x / 32) + (y / 32)) % 2 == 0;
            size_t idx = (y * w + x) * 4;
            uint8_t val = c ? 220 : 40;
            d[idx + 0] = val; d[idx + 1] = val; d[idx + 2] = val; d[idx + 3] = 255;
        }
    }
    return d;
}

void GenerateTorus(float mainRadius, float tubeRadius, int mainSegments, int tubeSegments,
    std::vector<Vertex>& outVertices, std::vector<uint32_t>& outIndices)
{
    outVertices.clear();
    outIndices.clear();

    for (int i = 0; i <= mainSegments; ++i) {
        float theta = i * 2.0f * glm::pi<float>() / mainSegments;
        float cosTheta = cos(theta);
        float sinTheta = sin(theta);

        for (int j = 0; j <= tubeSegments; ++j) {
            float phi = j * 2.0f * glm::pi<float>() / tubeSegments;
            float cosPhi = cos(phi);
            float sinPhi = sin(phi);

            float x = (mainRadius + tubeRadius * cosPhi) * cosTheta;
            float y = (mainRadius + tubeRadius * cosPhi) * sinTheta;
            float z = tubeRadius * sinPhi;

            float r = (cosTheta + 1.0f) * 0.5f;
            float g = (sinTheta + 1.0f) * 0.5f;
            float b = (sinPhi + 1.0f) * 0.5f;

            float nx = cosPhi * cosTheta;
            float ny = cosPhi * sinTheta;
            float nz = sinPhi;

            float u = (float)i / (float)mainSegments;
            float v = (float)j / (float)tubeSegments;
            outVertices.push_back({ glm::vec3(x, y, z), glm::vec3(r, g, b), glm::vec3(nx, ny, nz), glm::vec2(u * 4.0f, v * 2.0f) });
        }
    }

    for (int i = 0; i < mainSegments; ++i) {
        for (int j = 0; j < tubeSegments; ++j) {
            uint32_t first = (i * (tubeSegments + 1)) + j;
            uint32_t second = first + tubeSegments + 1;

            outIndices.push_back(first);
            outIndices.push_back(second);
            outIndices.push_back(first + 1);

            outIndices.push_back(second);
            outIndices.push_back(second + 1);
            outIndices.push_back(first + 1);
        }
    }
}

void GeneratePlane(float size, std::vector<Vertex>& outVertices, std::vector<uint32_t>& outIndices) {
    outVertices = {
        { glm::vec3(-size, -1.2f, -size), glm::vec3(0.7f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.0f, 0.0f) },
        { glm::vec3(size, -1.2f, -size), glm::vec3(0.7f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(6.0f, 0.0f) },
        { glm::vec3(size, -1.2f,  size), glm::vec3(0.7f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(6.0f, 6.0f) },
        { glm::vec3(-size, -1.2f,  size), glm::vec3(0.7f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.0f, 6.0f) }
    };
    outIndices = { 0, 1, 2, 2, 3, 0 };
}

void GenerateCube(float size, std::vector<Vertex>& outVertices, std::vector<uint32_t>& outIndices) {
    float s = size * 0.5f;
    outVertices = {
        { {-s, -s,  s}, {1,1,1}, {0, 0, 1}, {0,0} }, { { s, -s,  s}, {1,1,1}, {0, 0, 1}, {1,0} },
        { { s,  s,  s}, {1,1,1}, {0, 0, 1}, {1,1} }, { {-s,  s,  s}, {1,1,1}, {0, 0, 1}, {0,1} },
        
        { {-s, -s, -s}, {1,1,1}, {0, 0, -1}, {0,0} }, { {-s,  s, -s}, {1,1,1}, {0, 0, -1}, {0,0} },
        { { s,  s, -s}, {1,1,1}, {0, 0, -1}, {0,0} }, { { s, -s, -s}, {1,1,1}, {0, 0, -1}, {0,0} },

        { {-s,  s, -s}, {1,1,1}, {0, 1, 0}, {0,0} }, { {-s,  s,  s}, {1,1,1}, {0, 1, 0}, {0,0} },
        { { s,  s,  s}, {1,1,1}, {0, 1, 0}, {0,0} }, { { s,  s, -s}, {1,1,1}, {0, 1, 0}, {0,0} },

        { {-s, -s, -s}, {1,1,1}, {0, -1, 0}, {0,0} }, { { s, -s, -s}, {1,1,1}, {0, -1, 0}, {0,0} },
        { { s, -s,  s}, {1,1,1}, {0, -1, 0}, {0,0} }, { {-s, -s,  s}, {1,1,1}, {0, -1, 0}, {0,0} },

        { { s, -s, -s}, {1,1,1}, {1, 0, 0}, {0,0} }, { { s,  s, -s}, {1,1,1}, {1, 0, 0}, {0,0} },
        { { s,  s,  s}, {1,1,1}, {1, 0, 0}, {0,0} }, { { s, -s,  s}, {1,1,1}, {1, 0, 0}, {0,0} },
 
        { {-s, -s, -s}, {1,1,1}, {-1, 0, 0}, {0,0} }, { {-s, -s,  s}, {1,1,1}, {-1, 0, 0}, {0,0} },
        { {-s,  s,  s}, {1,1,1}, {-1, 0, 0}, {0,0} }, { {-s,  s, -s}, {1,1,1}, {-1, 0, 0}, {0,0} }
    };
    outIndices = {
         0,  1,  2,  2,  3,  0,
         4,  5,  6,  6,  7,  4,
         8,  9, 10, 10, 11,  8,
        12, 13, 14, 14, 15, 12,
        16, 17, 18, 18, 19, 16,
        20, 21, 22, 22, 23, 20
    };
}

std::vector<uint32_t> readShader(const std::string& filename) {
    std::ifstream file(filename, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open shader file: " << filename << "\n";
        return {};
    }
    size_t fileSize = (size_t)file.tellg();
    std::vector<uint32_t> buffer(fileSize / sizeof(uint32_t));
    file.seekg(0);
    file.read((char*)buffer.data(), fileSize);
    file.close();
    return buffer;
}

VkShaderModule createShaderModule(const std::vector<uint32_t>& code) {
    VkShaderModuleCreateInfo createInfo{ .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = code.size() * sizeof(uint32_t), .pCode = code.data() };
    VkShaderModule shaderModule;
    vkCreateShaderModule(graphics::internal::context.device, &createInfo, nullptr, &shaderModule);
    return shaderModule;
}

VkImageAspectFlags getShadowAspectFlags(VkFormat format) {
    if (format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return VK_IMAGE_ASPECT_DEPTH_BIT;
}

bool initialize() {
    auto& context = graphics::internal::context;
    GenerateTorus(1.0f, 0.3f, 32, 16, torusVertices, torusIndices);
    GeneratePlane(6.0f, planeVertices, planeIndices);
    GenerateCube(0.2f, cubeVertices, cubeIndices);

    VkCommandPoolCreateInfo pool_cmd_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = context.graphics_queue_index
    };
    vkCreateCommandPool(context.device, &pool_cmd_info, nullptr, &one_shot_command_pool);

    createGPUBuffer(torusVertices.data(), sizeof(Vertex) * torusVertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer);
    createGPUBuffer(torusIndices.data(), sizeof(uint32_t) * torusIndices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer);
    createGPUBuffer(planeVertices.data(), sizeof(Vertex) * planeVertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, plane_vertex_buffer);
    createGPUBuffer(planeIndices.data(), sizeof(uint32_t) * planeIndices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, plane_index_buffer);
    createGPUBuffer(cubeVertices.data(), sizeof(Vertex) * cubeVertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, cube_vertex_buffer);
    createGPUBuffer(cubeIndices.data(), sizeof(uint32_t) * cubeIndices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, cube_index_buffer);

    if (!createShadowResources()) return false;

    point_lights.push_back({ glm::vec3(1.5f, 1.0f, 1.0f), glm::vec3(1.0f, 0.8f, 0.4f), 5.0f });
    spot_lights.push_back({ glm::vec3(0.0f, 2.5f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(0.3f, 0.7f, 1.0f), 8.0f, 15.0f, 25.0f });

    if (!scene_uniform_buffer.create(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true)) return false;
    if (!point_lights_ssbo.create(sizeof(PointLightData) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) return false;
    if (!spot_lights_ssbo.create(sizeof(SpotLightData) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) return false;
    if (!cone_lines_vertex_buffer.create(sizeof(Vertex) * 4096, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true)) return false;

    VkPhysicalDeviceProperties dev_props;
    vkGetPhysicalDeviceProperties(context.physical_device, &dev_props);
    VkDeviceSize align = dev_props.limits.minUniformBufferOffsetAlignment;
    model_uniform_stride = (sizeof(ModelUniforms) + align - 1) & ~(align - 1);
    if (!dynamic_model_uniform_buffer.create(model_uniform_stride * MAX_MODELS, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true)) return false;

    uint8_t black[4] = { 0, 0, 0, 255 };
    createTextureFromPixels(black, 1, 1, default_black_texture);
    uint8_t white[4] = { 255, 255, 255, 255 };
    createTextureFromPixels(white, 1, 1, default_white_texture);

    textures.resize(4);
    std::vector<uint8_t> file_pixels;
    uint32_t fw = 0, fh = 0;
    if (loadBMP("texture.bmp", file_pixels, fw, fh) || loadBMP("../texture.bmp", file_pixels, fw, fh)) {
        createTextureFromPixels(file_pixels.data(), fw, fh, textures[0]);
    }
    else {
        auto b = genBricks(256, 256);
        createTextureFromPixels(b.data(), 256, 256, textures[0]);
    }
    auto n = genNoise(256, 256);
    createTextureFromPixels(n.data(), 256, 256, textures[1]);
    auto c = genChecker(256, 256);
    createTextureFromPixels(c.data(), 256, 256, textures[2]);
    textures[3] = default_white_texture;

    VkDescriptorSetLayoutBinding scene_bindings[] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT }
    };
    VkDescriptorSetLayoutCreateInfo scene_layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = scene_bindings
    };
    vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr, &scene_descriptor_set_layout);

    VkDescriptorSetLayoutBinding model_bindings[] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
    };
    VkDescriptorSetLayoutCreateInfo model_layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = model_bindings
    };
    vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr, &model_descriptor_set_layout);

    VkDescriptorPoolSize pool_sizes[] = {
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 10 },
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 10 },
        {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 10 },
        {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 64 }
    };
    VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 100,
        .poolSizeCount = sizeof(pool_sizes) / sizeof(pool_sizes[0]),
        .pPoolSizes = pool_sizes
    };
    vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool);

    VkDescriptorSetAllocateInfo scene_alloc_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &scene_descriptor_set_layout
    };
    vkAllocateDescriptorSets(context.device, &scene_alloc_info, &scene_descriptor_set);
    VkDescriptorBufferInfo scene_ubo_info = { .buffer = scene_uniform_buffer.buffer, .offset = 0, .range = sizeof(SceneUniforms) };
    VkDescriptorBufferInfo point_ssbo_info = { .buffer = point_lights_ssbo.buffer, .offset = 0, .range = sizeof(PointLightData) * MAX_LIGHTS };
    VkDescriptorBufferInfo spot_ssbo_info = { .buffer = spot_lights_ssbo.buffer, .offset = 0, .range = sizeof(SpotLightData) * MAX_LIGHTS };
    VkDescriptorImageInfo shadow_desc_info = {
        .sampler = shadow_sampler,
        .imageView = shadow_image_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    VkWriteDescriptorSet scene_writes[] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_descriptor_set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &scene_ubo_info },
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_descriptor_set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &point_ssbo_info },
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_descriptor_set, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &spot_ssbo_info },
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_descriptor_set, .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &shadow_desc_info }
    };
    vkUpdateDescriptorSets(context.device, 4, scene_writes, 0, nullptr);

    material_descriptor_sets.resize(textures.size());
    for (size_t i = 0; i < textures.size(); ++i) {
        VkDescriptorSetAllocateInfo mat_alloc = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &model_descriptor_set_layout
        };
        vkAllocateDescriptorSets(context.device, &mat_alloc, &material_descriptor_sets[i]);

        VkDescriptorBufferInfo dyn_buf_info = { dynamic_model_uniform_buffer.buffer, 0, sizeof(ModelUniforms) };
        VkDescriptorImageInfo albedo_info = { textures[i].sampler, textures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo spec_info = { default_white_texture.sampler, (i == 0 ? textures[0].view : default_white_texture.view), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorImageInfo emissive_info = { (i == 1 ? textures[1].sampler : default_black_texture.sampler), (i == 1 ? textures[1].view : default_black_texture.view), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

        VkWriteDescriptorSet writes[] = {
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = material_descriptor_sets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &dyn_buf_info },
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = material_descriptor_sets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &albedo_info },
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = material_descriptor_sets[i], .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &spec_info },
            {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = material_descriptor_sets[i], .dstBinding = 3, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &emissive_info }
        };
        vkUpdateDescriptorSets(context.device, 4, writes, 0, nullptr);
    }

    auto vertShaderCode = readShader("shaders/shader.vert.spv");
    if (vertShaderCode.empty()) vertShaderCode = readShader("../shaders/shader.vert.spv");
    auto fragShaderCode = readShader("shaders/shader.frag.spv");
    if (fragShaderCode.empty()) fragShaderCode = readShader("../shaders/shader.frag.spv");

    if (vertShaderCode.empty() || fragShaderCode.empty()) return false;

    VkShaderModule vertShaderModule = createShaderModule(vertShaderCode);
    VkShaderModule fragShaderModule = createShaderModule(fragShaderCode);

    VkPipelineShaderStageCreateInfo shaderStages[] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertShaderModule, .pName = "main" },
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragShaderModule, .pName = "main" }
    };

    VkVertexInputBindingDescription bindingDescription = { .binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription attributeDescriptions[] = {
        {.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position) },
        {.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, color) },
        {.location = 2, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal) },
        {.location = 3, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,    .offset = offsetof(Vertex, tex_coord) }
    };
    VkPipelineVertexInputStateCreateInfo vertexInputInfo = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &bindingDescription, .vertexAttributeDescriptionCount = 4, .pVertexAttributeDescriptions = attributeDescriptions };
    VkPipelineInputAssemblyStateCreateInfo inputAssembly = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, .primitiveRestartEnable = VK_FALSE };
    VkPipelineViewportStateCreateInfo viewportState = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 };
    VkPipelineRasterizationStateCreateInfo rasterizer = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .depthClampEnable = VK_FALSE, .rasterizerDiscardEnable = VK_FALSE, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
    VkPipelineMultisampleStateCreateInfo multisampling = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };

    VkPipelineDepthStencilStateCreateInfo depthStencil = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS };
    VkPipelineColorBlendAttachmentState colorBlendAttachment = { .blendEnable = VK_FALSE, .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT };
    VkPipelineColorBlendStateCreateInfo colorBlending = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &colorBlendAttachment };
    VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamicState = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2, .pDynamicStates = dynamicStates };

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushConstants)
    };

    VkDescriptorSetLayout setLayouts[] = { scene_descriptor_set_layout, model_descriptor_set_layout };
    VkPipelineLayoutCreateInfo pipelineLayoutInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = setLayouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range
    };
    vkCreatePipelineLayout(context.device, &pipelineLayoutInfo, nullptr, &pipeline_layout);

    VkGraphicsPipelineCreateInfo pipelineInfo = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = shaderStages,
        .pVertexInputState = &vertexInputInfo, .pInputAssemblyState = &inputAssembly, .pViewportState = &viewportState,
        .pRasterizationState = &rasterizer, .pMultisampleState = &multisampling, .pDepthStencilState = &depthStencil,
        .pColorBlendState = &colorBlending, .pDynamicState = &dynamicState, .layout = pipeline_layout, .renderPass = context.render_pass, .subpass = 0
    };
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &graphics_pipeline);
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &lines_pipeline);

    vkDestroyShaderModule(context.device, fragShaderModule, nullptr);
    vkDestroyShaderModule(context.device, vertShaderModule, nullptr);

    auto shadowVertCode = readShader("shaders/shadow.vert.spv");
    if (shadowVertCode.empty()) shadowVertCode = readShader("../shaders/shadow.vert.spv");
    if (shadowVertCode.empty()) {
        std::cerr << "Failed to find shadow.vert.spv!\n";
        return false;
    }
    VkShaderModule shadowVertModule = createShaderModule(shadowVertCode);

    VkPipelineShaderStageCreateInfo shadowStage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = shadowVertModule,
        .pName = "main"
    };

    VkVertexInputAttributeDescription shadowPosAttr = {
        .location = 0,
        .binding = 0,
        .format = VK_FORMAT_R32G32B32_SFLOAT,
        .offset = offsetof(Vertex, position)
    };
    VkPipelineVertexInputStateCreateInfo shadowVertexInput = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &bindingDescription,
        .vertexAttributeDescriptionCount = 1,
        .pVertexAttributeDescriptions = &shadowPosAttr
    };

    VkPipelineInputAssemblyStateCreateInfo shadowInputAssembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE
    };

    VkPipelineRasterizationStateCreateInfo shadowRasterizer = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f
    };

    VkDynamicState shadowDynStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS
    };
    VkPipelineDynamicStateCreateInfo shadowDynStateInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = shadowDynStates
    };

    VkPipelineRenderingCreateInfo shadowRenderingInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 0,
        .pColorAttachmentFormats = nullptr,
        .depthAttachmentFormat = shadow_depth_format
    };

    VkGraphicsPipelineCreateInfo shadowPipeInfo = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &shadowRenderingInfo,
        .stageCount = 1,
        .pStages = &shadowStage,
        .pVertexInputState = &shadowVertexInput,
        .pInputAssemblyState = &shadowInputAssembly,
        .pViewportState = &viewportState,
        .pRasterizationState = &shadowRasterizer,
        .pMultisampleState = &multisampling,
        .pDepthStencilState = &depthStencil,
        .pColorBlendState = nullptr,
        .pDynamicState = &shadowDynStateInfo,
        .layout = pipeline_layout,
        .renderPass = VK_NULL_HANDLE
    };
    vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &shadowPipeInfo, nullptr, &shadow_pipeline);
    vkDestroyShaderModule(context.device, shadowVertModule, nullptr);

    std::cout << "Successfully created Shadow Mapping Pipeline!\n";
    return true;
}

void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);

    if (graphics_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, graphics_pipeline, nullptr);
        graphics_pipeline = VK_NULL_HANDLE;
    }
    if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
        pipeline_layout = VK_NULL_HANDLE;
    }
    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
        descriptor_pool = VK_NULL_HANDLE;
    }
    if (model_descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, model_descriptor_set_layout, nullptr);
        model_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (scene_descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, scene_descriptor_set_layout, nullptr);
        scene_descriptor_set_layout = VK_NULL_HANDLE;
    }
    if (lines_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, lines_pipeline, nullptr);
        lines_pipeline = VK_NULL_HANDLE;
    }
    if (shadow_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
        shadow_pipeline = VK_NULL_HANDLE;
    }
    if (shadow_sampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, shadow_sampler, nullptr);
        shadow_sampler = VK_NULL_HANDLE;
    }
    if (shadow_image_view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, shadow_image_view, nullptr);
        shadow_image_view = VK_NULL_HANDLE;
    }
    if (shadow_image != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, shadow_image, shadow_image_allocation);
        shadow_image = VK_NULL_HANDLE;
    }
    if (one_shot_command_pool) vkDestroyCommandPool(context.device, one_shot_command_pool, nullptr);
    for (auto& tex : textures) tex.destroy();
    default_black_texture.destroy();
    default_white_texture.destroy();
    dynamic_model_uniform_buffer.destroy();

    cone_lines_vertex_buffer.destroy();
    cube_index_buffer.destroy();
    cube_vertex_buffer.destroy();
    spot_lights_ssbo.destroy();
    point_lights_ssbo.destroy();
    scene_uniform_buffer.destroy();
    plane_index_buffer.destroy();
    plane_vertex_buffer.destroy();
    index_buffer.destroy();
    vertex_buffer.destroy();
}

void update([[maybe_unused]] double time) {
    auto& context = graphics::internal::context;
    if (context.swapchain_extent.width == 0 || context.swapchain_extent.height == 0) {
        return;
    }

    ImGui::Begin("Lighting & Camera Controls");

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Perspective", &is_perspective);
        ImGui::SliderFloat3("Camera Position", camera_position, -10.0f, 10.0f);
        ImGui::SliderFloat3("Camera Target", camera_target, -5.0f, 5.0f);
        if (is_perspective) {
            ImGui::SliderFloat("FOV", &camera_fov, 20.0f, 90.0f);
        }
    }

    if (ImGui::CollapsingHeader("Directional & Ambient Light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Ambient Light", ambient_color);
        ImGui::SliderFloat3("Dir Light Direction", dir_light_direction, -1.0f, 1.0f);
        ImGui::ColorEdit3("Dir Light Color", dir_light_color);
        ImGui::SliderFloat("Dir Light Intensity", &dir_light_intensity, 0.0f, 5.0f);
    }

    if (ImGui::CollapsingHeader("Point Lights")) {
        if (ImGui::Button("Add Point Light") && point_lights.size() < MAX_LIGHTS) {
            point_lights.push_back({ glm::vec3(0.0f, 1.5f, 0.0f), glm::vec3(1.0f, 1.0f, 1.0f), 3.0f });
        }
        for (size_t i = 0; i < point_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            std::string label = "Point Light #" + std::to_string(i + 1);
            if (ImGui::TreeNode(label.c_str())) {
                ImGui::SliderFloat3("Position", &point_lights[i].position.x, -5.0f, 5.0f);
                ImGui::ColorEdit3("Color", &point_lights[i].color.x);
                ImGui::SliderFloat("Intensity", &point_lights[i].intensity, 0.0f, 20.0f);
                if (ImGui::Button("Remove")) {
                    point_lights.erase(point_lights.begin() + i);
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Spot Lights")) {
        if (ImGui::Button("Add Spot Light") && spot_lights.size() < MAX_LIGHTS) {
            spot_lights.push_back({ glm::vec3(0.0f, 2.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(1.0f, 1.0f, 1.0f), 5.0f, 15.0f, 25.0f });
        }
        for (size_t i = 0; i < spot_lights.size(); ++i) {
            ImGui::PushID(static_cast<int>(100 + i));
            std::string label = "Spot Light #" + std::to_string(i + 1);
            if (ImGui::TreeNode(label.c_str())) {
                ImGui::SliderFloat3("Position", &spot_lights[i].position.x, -5.0f, 5.0f);
                ImGui::SliderFloat3("Direction", &spot_lights[i].direction.x, -1.0f, 1.0f);
                ImGui::ColorEdit3("Color", &spot_lights[i].color.x);
                ImGui::SliderFloat("Intensity", &spot_lights[i].intensity, 0.0f, 30.0f);
                ImGui::SliderFloat("Inner Angle", &spot_lights[i].inner_angle, 1.0f, 60.0f);
                ImGui::SliderFloat("Outer Angle", &spot_lights[i].outer_angle, spot_lights[i].inner_angle, 80.0f);
                if (spot_lights[i].inner_angle > spot_lights[i].outer_angle) {
                    spot_lights[i].outer_angle = spot_lights[i].inner_angle;
                }
                if (ImGui::Button("Remove")) {
                    spot_lights.erase(spot_lights.begin() + i);
                    ImGui::TreePop();
                    ImGui::PopID();
                    break;
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Materials & Models", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Show Light Markers", &show_light_visualizers);

        ImGui::SeparatorText("Torus 1");
        const char* tex_names[] = { "0: Loaded", "1: Emissive Core", "2: Checkerboard", "3: Flat White" };
        const char* sample_modes[] = { "0: Normal", "1: Wobble & RGB Split ", "2: Frosted Glass", "3: Swirl Vortex" };

        ImGui::Combo("Texture 1", &torus_texture_idx, tex_names, 4);
        ImGui::Combo("Sampling Mode 1", &torus_sampling_mode, sample_modes, 4);
        ImGui::Checkbox("Use Vertex Gradient 1", &torus_use_vertex_gradient);
        ImGui::SliderFloat3("Position 1", torus_position, -5.0f, 5.0f);
        ImGui::SliderFloat3("Rotation 1", torus_rotation, 0.0f, glm::pi<float>() * 2.0f);
        ImGui::SliderFloat3("Scale 1", torus_scale, 0.1f, 3.0f);
        ImGui::ColorEdit3("Albedo 1", torus_albedo);
        ImGui::ColorEdit3("Specular 1", torus_specular);
        ImGui::SliderFloat("Shininess 1", &torus_shininess, 1.0f, 256.0f);

        ImGui::Text("Animation");
        ImGui::Checkbox("Play Animation", &animate);
        ImGui::SliderFloat("Speed", &anim_speed, 0.1f, 5.0f);
        ImGui::SliderFloat("Radius", &anim_radius, 0.5f, 3.0f);

        ImGui::SeparatorText("Torus 2");
        ImGui::Combo("Texture 2", &torus2_texture_idx, tex_names, 4);
        ImGui::Checkbox("Use Vertex Gradient 2", &torus2_use_vertex_gradient);
        ImGui::SliderFloat3("Position 2", torus2_position, -5.0f, 5.0f);
        ImGui::SliderFloat3("Scale 2", torus2_scale, 0.1f, 3.0f);
        ImGui::ColorEdit3("Albedo 2", torus2_albedo);
        ImGui::ColorEdit3("Specular 2", torus2_specular);
        ImGui::SliderFloat("Shininess 2", &torus2_shininess, 1.0f, 256.0f);

        ImGui::SeparatorText("Floor");
        ImGui::Combo("Floor Texture", &floor_texture_idx, tex_names, 4);
        ImGui::ColorEdit3("Floor Albedo", floor_albedo);
        ImGui::ColorEdit3("Floor Specular", floor_specular);
        ImGui::SliderFloat("Floor Shininess", &floor_shininess, 1.0f, 128.0f);
    }
    if (ImGui::CollapsingHeader("Shadow Map Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* shadow_sources[] = { "Directional Light (Sun)", "Spot Light #1" };
        ImGui::Combo("Shadow Light Source", &shadow_source_type, shadow_sources, 2);
        if (shadow_source_type == 0) {
            ImGui::SliderFloat("Ortho Size (Coverage)", &shadow_ortho_size, 2.0f, 20.0f);
        }
        ImGui::SliderFloat("Depth Bias Constant", &shadow_depth_bias_constant, 0.0f, 10.0f);
        ImGui::SliderFloat("Depth Bias Slope", &shadow_depth_bias_slope, 0.0f, 10.0f);
    }
    ImGui::End();

    anim_time = static_cast<float>(time);

    float aspect = (float)context.swapchain_extent.width / (float)context.swapchain_extent.height;

    glm::mat4 proj;
    if (is_perspective) {
        proj = glm::perspective(glm::radians(camera_fov), aspect, 0.1f, 100.0f);
    }
    else {
        float ortho_size = 3.0f;
        proj = glm::ortho(-ortho_size * aspect, ortho_size * aspect, -ortho_size, ortho_size, -10.0f, 100.0f);
    }
    proj[1][1] *= -1;

    glm::vec3 eye = glm::vec3(camera_position[0], camera_position[1], camera_position[2]);
    glm::vec3 center = glm::vec3(camera_target[0], camera_target[1], camera_target[2]);
    glm::mat4 view = glm::lookAt(eye, center, glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 light_proj, light_view;
    if (shadow_source_type == 0 || spot_lights.empty()) {
        float s = shadow_ortho_size;
        light_proj = glm::ortho(-s, s, -s, s, 0.1f, 30.0f);
        light_proj[1][1] *= -1;

        glm::vec3 light_dir = glm::normalize(glm::vec3(dir_light_direction[0], dir_light_direction[1], dir_light_direction[2]));
        glm::vec3 light_pos = -light_dir * 8.0f;
        light_view = glm::lookAt(light_pos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    }
    else {
        float fov = glm::radians(spot_lights[0].outer_angle * 2.0f);
        light_proj = glm::perspective(fov, 1.0f, 0.1f, 25.0f);
        light_proj[1][1] *= -1;

        glm::vec3 light_pos = spot_lights[0].position;
        glm::vec3 light_dir = glm::normalize(spot_lights[0].direction);
        glm::vec3 up = (std::abs(light_dir.y) < 0.99f) ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        light_view = glm::lookAt(light_pos, light_pos + light_dir, up);
    }
    glm::mat4 shadow_matrix = light_proj * light_view;

    SceneUniforms scene_ubo{};
    scene_ubo.view_projection = proj * view;
    scene_ubo.shadow_projection = shadow_matrix;
    scene_ubo.camera_position = eye;
    scene_ubo.directional_light_direction = glm::normalize(glm::vec3(dir_light_direction[0], dir_light_direction[1], dir_light_direction[2]));
    scene_ubo.directional_light_color = glm::vec3(dir_light_color[0], dir_light_color[1], dir_light_color[2]) * dir_light_intensity;
    scene_ubo.ambient_light = glm::vec3(ambient_color[0], ambient_color[1], ambient_color[2]);
    scene_ubo.point_light_count = static_cast<uint32_t>(point_lights.size());
    scene_ubo.spot_light_count = static_cast<uint32_t>(spot_lights.size());
    scene_ubo.shadow_source_type = static_cast<uint32_t>(shadow_source_type);
    scene_uniform_buffer.upload(&scene_ubo, sizeof(scene_ubo));

    std::vector<PointLightData> point_data(point_lights.size());
    for (size_t i = 0; i < point_lights.size(); ++i) {
        point_data[i].position = glm::vec4(point_lights[i].position, 1.0f);
        point_data[i].color = glm::vec4(point_lights[i].color * point_lights[i].intensity, 1.0f);
    }
    if (!point_data.empty()) {
        point_lights_ssbo.upload(point_data.data(), sizeof(PointLightData) * point_data.size());
    }

    std::vector<SpotLightData> spot_data(spot_lights.size());
    for (size_t i = 0; i < spot_lights.size(); ++i) {
        spot_data[i].position = glm::vec4(spot_lights[i].position, 1.0f);
        spot_data[i].direction = glm::vec4(glm::normalize(spot_lights[i].direction), 0.0f);
        spot_data[i].color = glm::vec4(spot_lights[i].color * spot_lights[i].intensity, 1.0f);
        spot_data[i].angles = glm::vec4(
            cos(glm::radians(spot_lights[i].inner_angle)),
            cos(glm::radians(spot_lights[i].outer_angle)),
            0.0f, 0.0f
        );
    }
    if (!spot_data.empty()) {
        spot_lights_ssbo.upload(spot_data.data(), sizeof(SpotLightData) * spot_data.size());
    }
    
    glm::mat4 model1 = glm::mat4(1.0f);

    float posX = torus_position[0] + (animate ? cos(anim_time) * anim_radius : 0.0f);
    float posY = torus_position[1] + (animate ? sin(anim_time) * anim_radius : 0.0f);
    float rotZ = torus_rotation[2] + (animate ? anim_time * 2.0f : 0.0f);

    model1 = glm::translate(model1, glm::vec3(posX, posY, torus_position[2]));
    model1 = glm::rotate(model1, torus_rotation[0], glm::vec3(1.0f, 0.0f, 0.0f));
    model1 = glm::rotate(model1, torus_rotation[1], glm::vec3(0.0f, 1.0f, 0.0f));
    model1 = glm::rotate(model1, rotZ, glm::vec3(0.0f, 0.0f, 1.0f));
    model1 = glm::scale(model1, glm::vec3(torus_scale[0], torus_scale[1], torus_scale[2]));
    
    ModelUniforms model1_ubo{};
    model1_ubo.model = model1;
    model1_ubo.albedo = glm::vec3(torus_albedo[0], torus_albedo[1], torus_albedo[2]);
    model1_ubo.specular = glm::vec3(torus_specular[0], torus_specular[1], torus_specular[2]);
    model1_ubo.alpha = torus_shininess;
    model1_ubo.is_unlit = 0;
    model1_ubo.use_vertex_color = torus_use_vertex_gradient ? 1 : 0;
    dynamic_model_uniform_buffer.upload(&model1_ubo, sizeof(model1_ubo), 0 * model_uniform_stride);

    glm::mat4 model2 = glm::mat4(1.0f);
    model2 = glm::translate(model2, glm::vec3(torus2_position[0], torus2_position[1], torus2_position[2]));
    model2 = glm::rotate(model2, (float)time * 1.5f, glm::vec3(0.0f, 1.0f, 0.5f));
    model2 = glm::scale(model2, glm::vec3(torus2_scale[0], torus2_scale[1], torus2_scale[2]));

    ModelUniforms model2_ubo{};
    model2_ubo.model = model2;
    model2_ubo.albedo = glm::vec3(torus2_albedo[0], torus2_albedo[1], torus2_albedo[2]);
    model2_ubo.specular = glm::vec3(torus2_specular[0], torus2_specular[1], torus2_specular[2]);
    model2_ubo.alpha = torus2_shininess;
    model2_ubo.is_unlit = 0;
    model2_ubo.use_vertex_color = torus2_use_vertex_gradient ? 1 : 0;
    dynamic_model_uniform_buffer.upload(&model2_ubo, sizeof(model2_ubo), 1 * model_uniform_stride);

    ModelUniforms floor_ubo{};
    floor_ubo.model = glm::mat4(1.0f);
    floor_ubo.albedo = glm::vec3(floor_albedo[0], floor_albedo[1], floor_albedo[2]);
    floor_ubo.specular = glm::vec3(floor_specular[0], floor_specular[1], floor_specular[2]);
    floor_ubo.alpha = floor_shininess;
    floor_ubo.is_unlit = 0;
    floor_ubo.use_vertex_color = 0;
    dynamic_model_uniform_buffer.upload(&floor_ubo, sizeof(floor_ubo), 2 * model_uniform_stride);

    std::vector<Vertex> cone_lines;
    for (const auto& spot : spot_lights) {
        glm::vec3 pos = spot.position;
        glm::vec3 dir = glm::normalize(spot.direction);
        float dist = 2.0f;
        float radius = dist * tan(glm::radians(spot.outer_angle));
        glm::vec3 base_center = pos + dir * dist;
        glm::vec3 up = (std::abs(dir.y) < 0.99f) ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        glm::vec3 right = glm::normalize(glm::cross(dir, up));
        up = glm::cross(right, dir);
        cone_lines.push_back({ pos, {1.0f, 1.0f, 0.0f}, {0,1,0} });
        cone_lines.push_back({ base_center, {1.0f, 1.0f, 0.0f}, {0,1,0} });

        constexpr int segments = 24;
        std::vector<glm::vec3> circle_pts(segments);
        for (int i = 0; i < segments; ++i) {
            float angle = i * 2.0f * glm::pi<float>() / segments;
            circle_pts[i] = base_center + (right * cos(angle) + up * sin(angle)) * radius;
        }

        for (int i = 0; i < segments; ++i) {
            cone_lines.push_back({ circle_pts[i], {1.0f, 1.0f, 1.0f}, {0,1,0} });
            cone_lines.push_back({ circle_pts[(i + 1) % segments], {1.0f, 1.0f, 1.0f}, {0,1,0} });

            if (i % (segments / 4) == 0) {
                cone_lines.push_back({ pos, {1.0f, 1.0f, 1.0f}, {0,1,0} });
                cone_lines.push_back({ circle_pts[i], {1.0f, 1.0f, 1.0f}, {0,1,0} });
            }
        }
    }
    cone_vertex_count = static_cast<uint32_t>(cone_lines.size());
    if (cone_vertex_count > 0) {
        cone_lines_vertex_buffer.upload(cone_lines.data(), sizeof(Vertex) * cone_vertex_count);
    }
}

void render(const graphics::internal::FrameData& fd) {
    if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
        return;
    }

    auto& context = graphics::internal::context;

    if (context.swapchain_extent.width == 0 || context.swapchain_extent.height == 0) {
        return;
    }

    vkResetCommandBuffer(fd.command_buffer, 0);

    const VkCommandBufferBeginInfo command_buffer_begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };

    vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin);

    const VkClearValue clear_values[] = {
        {.color = {.float32 = { 0.15f, 0.15f, 0.18f, 1.0f } } },
        {.depthStencil = { 1.0f, 0 } },
    };

    const VkRenderPassBeginInfo render_pass_begin = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {.extent = context.swapchain_extent },
        .clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
        .pClearValues = clear_values,
    };

    VkBuffer planeBuffers[] = { plane_vertex_buffer.buffer };
    VkDeviceSize planeOffsets[] = { 0 };
    uint32_t floor_dyn_offset = 2 * static_cast<uint32_t>(model_uniform_stride);
    VkBuffer vertexBuffers[] = { vertex_buffer.buffer };
    VkDeviceSize offsets[] = { 0 };
    uint32_t t1_dyn_offset = 0 * static_cast<uint32_t>(model_uniform_stride);
    uint32_t t2_dyn_offset = 1 * static_cast<uint32_t>(model_uniform_stride);

    {
        VkImageMemoryBarrier to_write_barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = shadow_image,
            .subresourceRange = { getShadowAspectFlags(shadow_depth_format), 0, 1, 0, 1 }
        };
        vkCmdPipelineBarrier(fd.command_buffer,
            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            0, 0, nullptr, 0, nullptr, 1, &to_write_barrier);

        VkRenderingAttachmentInfo depth_attachment_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = shadow_image_view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = {.depthStencil = { 1.0f, 0 } }
        };

        VkRenderingInfo rendering_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { {0, 0}, { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE } },
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pDepthAttachment = &depth_attachment_info
        };

        vkCmdBeginRendering(fd.command_buffer, &rendering_info);

        VkViewport shadow_viewport = { 0.0f, 0.0f, (float)SHADOW_MAP_SIZE, (float)SHADOW_MAP_SIZE, 0.0f, 1.0f };
        vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);

        VkRect2D shadow_scissor = { {0, 0}, { SHADOW_MAP_SIZE, SHADOW_MAP_SIZE } };
        vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);

        vkCmdSetDepthBias(fd.command_buffer, shadow_depth_bias_constant, 0.0f, shadow_depth_bias_slope);

        vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);

        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, planeBuffers, planeOffsets);
        vkCmdBindIndexBuffer(fd.command_buffer, plane_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets[floor_texture_idx], 1, &floor_dyn_offset);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(planeIndices.size()), 1, 0, 0, 0);

        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);
        vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets[torus_texture_idx], 1, &t1_dyn_offset);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(torusIndices.size()), 1, 0, 0, 0);

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets[torus2_texture_idx], 1, &t2_dyn_offset);
        vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(torusIndices.size()), 1, 0, 0, 0);

        vkCmdEndRendering(fd.command_buffer);

        VkImageMemoryBarrier to_read_barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = shadow_image,
            .subresourceRange = { getShadowAspectFlags(shadow_depth_format), 0, 1, 0, 1 }
        };
        vkCmdPipelineBarrier(fd.command_buffer,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &to_read_barrier);
    }

    vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics_pipeline);

    VkViewport viewport = {
        .x = 0.0f,
        .y = 0.0f,
        .width = (float)context.swapchain_extent.width,
        .height = (float)context.swapchain_extent.height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f
    };
    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    VkRect2D scissor = {
        .offset = {0, 0},
        .extent = context.swapchain_extent
    };
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_descriptor_set, 0, nullptr);
    
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, planeBuffers, planeOffsets);
    vkCmdBindIndexBuffer(fd.command_buffer, plane_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets[floor_texture_idx], 1, &floor_dyn_offset);
    PushConstants pc_std = { 0u, anim_time };
    vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc_std);
    vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(planeIndices.size()), 1, 0, 0, 0);
    
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);
    vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets[torus_texture_idx], 1, &t1_dyn_offset);
    PushConstants pc_t1 = { static_cast<uint32_t>(torus_sampling_mode), anim_time };
    vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc_t1);
    vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(torusIndices.size()), 1, 0, 0, 0);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets[torus2_texture_idx], 1, &t2_dyn_offset);
    vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc_std);
    vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(torusIndices.size()), 1, 0, 0, 0);

    if (show_light_visualizers) {
        uint32_t marker_idx = 0;

        VkBuffer cubeBufs[] = { cube_vertex_buffer.buffer };
        VkDeviceSize cubeOffsets[] = { 0 };
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, cubeBufs, cubeOffsets);
        vkCmdBindIndexBuffer(fd.command_buffer, cube_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

        for (const auto& light : point_lights) {
            if (marker_idx >= MAX_MARKERS) break;

            glm::mat4 light_model = glm::translate(glm::mat4(1.0f), light.position);
            light_model = glm::scale(light_model, glm::vec3(0.12f));

            ModelUniforms unlit_data{};
            unlit_data.model = light_model;
            unlit_data.albedo = light.color;
            unlit_data.is_unlit = 1;
            unlit_data.use_vertex_color = 0;

            uint32_t marker_slot = 3 + marker_idx;
            dynamic_model_uniform_buffer.upload(&unlit_data, sizeof(unlit_data), marker_slot * model_uniform_stride);
            uint32_t m_offset = marker_slot * static_cast<uint32_t>(model_uniform_stride);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets.back(), 1, &m_offset);
            vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(cubeIndices.size()), 1, 0, 0, 0);
            marker_idx++;
        }

        for (const auto& spot : spot_lights) {
            if (marker_idx >= MAX_MODELS - 10) break;

            glm::mat4 spot_model = glm::translate(glm::mat4(1.0f), spot.position);
            spot_model = glm::scale(spot_model, glm::vec3(0.15f));

            ModelUniforms unlit_data{};
            unlit_data.model = spot_model;
            unlit_data.albedo = spot.color;
            unlit_data.is_unlit = 1;
            unlit_data.use_vertex_color = 0;

            uint32_t slot = 3 + marker_idx;
            dynamic_model_uniform_buffer.upload(&unlit_data, sizeof(unlit_data), slot * model_uniform_stride);

            uint32_t marker_offset = slot * static_cast<uint32_t>(model_uniform_stride);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets.back(), 1, &marker_offset);
            vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(cubeIndices.size()), 1, 0, 0, 0);
            marker_idx++;
        }

        if (cone_vertex_count > 0 && marker_idx < MAX_MODELS - 10) {
            vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, lines_pipeline);

            VkBuffer lineBufs[] = { cone_lines_vertex_buffer.buffer };
            VkDeviceSize lineOffsets[] = { 0 };
            vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, lineBufs, lineOffsets);

            ModelUniforms line_model_data{};
            line_model_data.model = glm::mat4(1.0f);
            line_model_data.is_unlit = 1;
            line_model_data.use_vertex_color = 1;

            uint32_t slot = 3 + marker_idx;
            dynamic_model_uniform_buffer.upload(&line_model_data, sizeof(line_model_data), slot * model_uniform_stride);

            uint32_t marker_offset = slot * static_cast<uint32_t>(model_uniform_stride);
            vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &material_descriptor_sets.back(), 1, &marker_offset);
            vkCmdDraw(fd.command_buffer, cone_vertex_count, 1, 0, 0);
        }
    }
    
    vkCmdEndRenderPass(fd.command_buffer);
    vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application