/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "shaders.h"
#include "vulkan_common.h"
#include "vulkan_context.h"

namespace lczero {
namespace vulkan_backend {
namespace {

TEST(BumpAllocatorTest, AlignsAndRejectsOverflow) {
  BumpAllocator allocator(256, 64);
  const BumpAllocator::Slice first = allocator.Allocate(4);
  EXPECT_EQ(first.offset, 0u);
  EXPECT_EQ(first.size, 4u);
  const BumpAllocator::Slice second = allocator.Allocate(8);
  EXPECT_EQ(second.offset, 64u);
  EXPECT_EQ(second.size, 8u);
  EXPECT_EQ(allocator.Used(), 72u);
  EXPECT_THROW(allocator.Allocate(1024), Exception);
  allocator.Reset();
  EXPECT_EQ(allocator.Used(), 0u);
}

TEST(BumpAllocatorTest, RejectsNonPowerOfTwoAlignment) {
  EXPECT_THROW(BumpAllocator(64, 48), Exception);
}

TEST(BumpAllocatorTest, EnforcesMaxRange) {
  EXPECT_EQ(BumpAllocator(256, 64).MaxRange(), kDefaultArenaRange);
  EXPECT_THROW(BumpAllocator(256, 64, 0), Exception);
  EXPECT_THROW(BumpAllocator(256, 64, 128), Exception);
  BumpAllocator clamped(256, 64, uint64_t{1} << 40);
  EXPECT_EQ(clamped.MaxRange(), uint64_t{UINT32_MAX});
  BumpAllocator limited(192, 64, 192);
  EXPECT_EQ(limited.MaxRange(), 192u);
  EXPECT_EQ(limited.Allocate(4).offset, 0u);
  EXPECT_EQ(limited.Allocate(8).offset, 64u);
  EXPECT_THROW(limited.Allocate(121), Exception);
  EXPECT_EQ(limited.Used(), 72u);
}

TEST(BumpAllocatorTest, RejectsInvalidCapacityAndZeroSize) {
  EXPECT_THROW(BumpAllocator(uint64_t{UINT32_MAX} + 1, 64), Exception);
  BumpAllocator allocator(128, 64);
  EXPECT_THROW(allocator.Allocate(0), Exception);
  EXPECT_EQ(allocator.Used(), 0u);
  EXPECT_THROW(allocator.Allocate(UINT64_MAX), Exception);
  EXPECT_EQ(allocator.Used(), 0u);
  EXPECT_THROW(allocator.Allocate(129), Exception);
  EXPECT_EQ(allocator.Used(), 0u);
  BumpAllocator tight(72, 64);
  EXPECT_EQ(tight.Allocate(4).offset, 0u);
  EXPECT_EQ(tight.Allocate(8).offset, 64u);
  EXPECT_EQ(tight.Used(), 72u);
  EXPECT_THROW(tight.Allocate(1), Exception);
}

TEST(VkCommonHelpersTest, DivUpAndResultNames) {
  EXPECT_EQ(DivUp(0, 7), 0u);
  EXPECT_EQ(DivUp(7, 7), 1u);
  EXPECT_EQ(DivUp(8, 7), 2u);
  EXPECT_EQ(DivUp(UINT64_MAX, 2), UINT64_MAX / 2 + 1);
  EXPECT_THROW(DivUp(1, 0), Exception);
  EXPECT_EQ(VkResultName(VK_SUCCESS), "VK_SUCCESS");
  EXPECT_EQ(VkResultName(VK_NOT_READY), "VK_NOT_READY");
  EXPECT_EQ(VkResultName(VK_PIPELINE_COMPILE_REQUIRED),
            "VK_PIPELINE_COMPILE_REQUIRED");
  EXPECT_NE(VkResultName(static_cast<VkResult>(123456)).find("123456"),
            std::string::npos);
}

struct FakeDeleter {
  static void Destroy(int* parent, int* handle) noexcept {
    if (parent != nullptr && handle != nullptr) *parent += *handle;
  }
};

TEST(UniqueHandleTest, MoveClearsParent) {
  int total = 0;
  int value = 7;
  UniqueHandle<int*, int*, FakeDeleter> first(&value, &total);
  EXPECT_EQ(first.GetParent(), &total);
  UniqueHandle<int*, int*, FakeDeleter> moved(std::move(first));
  EXPECT_EQ(first.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(first.GetParent(), nullptr);
  EXPECT_EQ(moved.GetParent(), &total);
  UniqueHandle<int*, int*, FakeDeleter> assigned;
  assigned = std::move(moved);
  EXPECT_EQ(moved.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(moved.GetParent(), nullptr);
  EXPECT_EQ(assigned.GetParent(), &total);
  assigned.Reset();
  EXPECT_EQ(total, 7);
  EXPECT_EQ(assigned.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(assigned.GetParent(), nullptr);
  assigned.Reset();
  EXPECT_EQ(total, 7);
}

TEST(VulkanLoaderTest, LoadsOrReportsMissingLoader) {
  VulkanLoader& loader = VulkanLoader::Get();
  EXPECT_TRUE(loader.Loaded() || !loader.Error().empty());
  if (loader.Loaded()) {
    EXPECT_NE(loader.vkGetInstanceProcAddr, nullptr);
    EXPECT_NE(loader.vkCreateInstance, nullptr);
    EXPECT_GE(loader.ApiVersion(), VK_API_VERSION_1_0);
  }
}

namespace {

struct TempDirectoryCleanup {
  std::filesystem::path path;
  ~TempDirectoryCleanup() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

}  // namespace

TEST(VulkanPipelineCacheTest, SaveReloadCorruptAndUnwritable) {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) GTEST_SKIP() << loader.Error();
  {
    Instance instance(/*enable_validation=*/false);
    if (EnumerateComputeDevices(instance).empty()) {
      GTEST_SKIP() << "No Vulkan 1.3 device.";
    }
  }
  const uint64_t stamp = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("lc0_vulkan_pipeline_cache_test_" + std::to_string(stamp));
  std::error_code error;
  ASSERT_TRUE(std::filesystem::create_directories(dir, error))
      << error.message();
  TempDirectoryCleanup cleanup{dir};

  VulkanContext& context = VulkanContext::Get(0);
  context.GetPipeline(KernelId::kExpandPlanes, 0);

  const std::filesystem::path cache_path = dir / "pipeline_cache.bin";
  context.SavePipelineCache(cache_path.string());
  ASSERT_TRUE(std::filesystem::exists(cache_path));
  const uint64_t cache_size = std::filesystem::file_size(cache_path);
  EXPECT_GT(cache_size, 0u);
  EXPECT_LE(cache_size, kMaxPipelineCacheFileSize);
  // Saving to an existing destination replaces it.
  context.SavePipelineCache(cache_path.string());
  ASSERT_TRUE(std::filesystem::exists(cache_path));
  EXPECT_EQ(std::filesystem::file_size(cache_path), cache_size);
  EXPECT_NO_THROW(context.LoadPipelineCache(cache_path.string()));
  EXPECT_FALSE(context.IsPoisoned());
  EXPECT_NO_THROW(context.GetPipeline(KernelId::kExpandPlanes, 0));

  const std::filesystem::path corrupt_path = dir / "corrupt.bin";
  {
    std::ofstream corrupt(corrupt_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(corrupt.good());
    const char garbage[] = "not a Vulkan pipeline cache";
    corrupt.write(garbage, sizeof(garbage) - 1);
  }
  EXPECT_NO_THROW(context.LoadPipelineCache(corrupt_path.string()));
  EXPECT_FALSE(context.IsPoisoned());
  EXPECT_NO_THROW(context.GetPipeline(KernelId::kExpandPlanes, 0));

  const std::filesystem::path oversized_path = dir / "oversized.bin";
  {
    std::ofstream oversized(oversized_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(oversized.good());
  }
  std::filesystem::resize_file(oversized_path, kMaxPipelineCacheFileSize + 1,
                               error);
  ASSERT_FALSE(error) << error.message();
  EXPECT_NO_THROW(context.LoadPipelineCache(oversized_path.string()));
  EXPECT_FALSE(context.IsPoisoned());

  const std::filesystem::path blocker = dir / "blocker";
  {
    std::ofstream blocker_file(blocker, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(blocker_file.good());
  }
  const std::filesystem::path unwritable = blocker / "cache.bin";
  EXPECT_NO_THROW(context.SavePipelineCache(unwritable.string()));
  EXPECT_FALSE(std::filesystem::exists(unwritable));
  const std::filesystem::path missing_parent = dir / "missing" / "cache.bin";
  EXPECT_NO_THROW(context.SavePipelineCache(missing_parent.string()));
  EXPECT_FALSE(std::filesystem::exists(missing_parent));

  const std::filesystem::path target_dir = dir / "target_dir";
  ASSERT_TRUE(std::filesystem::create_directories(target_dir, error));
  EXPECT_NO_THROW(context.SavePipelineCache(target_dir.string()));
  EXPECT_TRUE(std::filesystem::is_directory(target_dir));
  const std::filesystem::path no_filename = dir / "trailing" / "";
  EXPECT_NO_THROW(context.SavePipelineCache(no_filename.string()));
  int temp_leftovers = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
      ++temp_leftovers;
    }
  }
  EXPECT_EQ(temp_leftovers, 0);
}

TEST(VulkanLoaderTest, MissingLibraryFailsCleanly) {
  VulkanLoader missing({"lc0_no_such_vulkan_loader_12345"});
  EXPECT_FALSE(missing.Loaded());
  EXPECT_FALSE(missing.Error().empty());
  EXPECT_EQ(missing.ApiVersion(), 0u);
  EXPECT_EQ(missing.vkGetInstanceProcAddr, nullptr);
  InstanceDispatch dispatch;
  EXPECT_THROW(missing.LoadInstance(VK_NULL_HANDLE, &dispatch, false),
               Exception);
  EXPECT_THROW(missing.LoadDevice(dispatch, VK_NULL_HANDLE, nullptr),
               Exception);
}

TEST(VulkanLoaderTest, PartialLibraryFailsCleanly) {
#if defined(_WIN32)
  const char* plain_library = "kernel32.dll";
#elif defined(__APPLE__)
  const char* plain_library = "libSystem.B.dylib";
#else
  const char* plain_library = "libc.so.6";
#endif
  VulkanLoader partial({plain_library});
  EXPECT_FALSE(partial.Loaded());
  EXPECT_NE(partial.Error().find("vkGetInstanceProcAddr"), std::string::npos);
  EXPECT_EQ(partial.vkGetInstanceProcAddr, nullptr);
}

TEST(VulkanLoaderTest, LoadInstanceRejectsNullHandle) {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) GTEST_SKIP() << loader.Error();
  InstanceDispatch dispatch;
  EXPECT_THROW(loader.LoadInstance(VK_NULL_HANDLE, &dispatch, false),
               Exception);
  EXPECT_THROW(loader.LoadInstance(VK_NULL_HANDLE, nullptr, false), Exception);
}

TEST(InstanceTest, CreatesWithoutValidation) {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) GTEST_SKIP() << loader.Error();
  Instance instance(/*enable_validation=*/false);
  EXPECT_NE(instance.Get(), VK_NULL_HANDLE);
  EXPECT_FALSE(instance.ValidationEnabled());
  EXPECT_NE(instance.Dispatch().vkDestroyInstance, nullptr);
  EXPECT_NE(instance.Dispatch().vkGetDeviceProcAddr, nullptr);
  EXPECT_NE(instance.Dispatch().vkCreateDevice, nullptr);
  EXPECT_EQ(instance.Dispatch().vkCreateDebugUtilsMessengerEXT, nullptr);
  EXPECT_EQ(instance.Dispatch().vkDestroyDebugUtilsMessengerEXT, nullptr);
}

TEST(InstanceTest, ValidationRequiresLayerAndWorksWhenPresent) {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) GTEST_SKIP() << loader.Error();
  const std::vector<VkLayerProperties> layers =
      EnumerateVulkanArray<VkLayerProperties>(
          [&loader](uint32_t* count, VkLayerProperties* data) {
            return loader.vkEnumerateInstanceLayerProperties(count, data);
          });
  const bool has_validation = std::any_of(
      layers.begin(), layers.end(), [](const VkLayerProperties& layer) {
        return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
      });
  if (!has_validation) {
    EXPECT_THROW(Instance(/*enable_validation=*/true), Exception);
    return;
  }
  ValidationErrorCount().store(0);
  {
    Instance instance(/*enable_validation=*/true);
    EXPECT_TRUE(instance.ValidationEnabled());
    EXPECT_NE(instance.Dispatch().vkCreateDebugUtilsMessengerEXT, nullptr);
    EXPECT_NE(instance.Dispatch().vkDestroyDebugUtilsMessengerEXT, nullptr);
    const std::vector<PhysicalDeviceInfo> devices =
        EnumerateComputeDevices(instance);
    if (!devices.empty()) {
      const PhysicalDeviceInfo info = PickPhysicalDevice(instance, 0);
      Device device(instance, info.physical_device, info.queue_family, {});
      device.WaitIdle();
    }
  }
  EXPECT_EQ(ValidationErrorCount().load(), 0);
}

TEST(VulkanDeviceTest, CreatesDeviceAndExercisesMovesAndSync) {
  VulkanLoader& loader = VulkanLoader::Get();
  if (!loader.Loaded()) GTEST_SKIP() << loader.Error();
  Instance instance(/*enable_validation=*/false);
  std::vector<PhysicalDeviceInfo> devices = EnumerateComputeDevices(instance);
  if (devices.empty()) GTEST_SKIP() << "No Vulkan 1.3 device.";
  const PhysicalDeviceInfo info = PickPhysicalDevice(instance, 0);
  Device device(instance, info.physical_device, info.queue_family, {});
  EXPECT_NE(device.Get(), VK_NULL_HANDLE);
  EXPECT_NE(device.Queue(), VK_NULL_HANDLE);
  EXPECT_NE(device.Dispatch().vkQueueSubmit2, nullptr);
  EXPECT_NE(device.Dispatch().vkDestroyDevice, nullptr);
  EXPECT_GT(device.Properties().limits.maxComputeSharedMemorySize, 0u);
  EXPECT_THROW(Device(instance, info.physical_device, info.queue_family,
                      Device::Options{false, 3}),
               Exception);
  EXPECT_THROW(Device(instance, info.physical_device, UINT32_MAX, {}),
               Exception);
  EXPECT_THROW(
      Device(instance, info.physical_device, info.queue_family + 100, {}),
      Exception);

  VkPhysicalDeviceSubgroupSizeControlProperties subgroup_props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  VkPhysicalDeviceProperties2 props2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props2.pNext = &subgroup_props;
  instance.Dispatch().vkGetPhysicalDeviceProperties2(info.physical_device,
                                                     &props2);
  EXPECT_EQ(device.MinSubgroupSize(), subgroup_props.minSubgroupSize);
  EXPECT_EQ(device.MaxSubgroupSize(), subgroup_props.maxSubgroupSize);
  EXPECT_EQ(device.RequiredSubgroupSizeStages(),
            subgroup_props.requiredSubgroupSizeStages);
  if (device.HasComputeFullSubgroups()) {
    EXPECT_TRUE(device.HasSubgroupSizeControl());
  }
  if (subgroup_props.maxSubgroupSize > 0) {
    EXPECT_THROW(
        Device(instance, info.physical_device, info.queue_family,
               Device::Options{false, subgroup_props.maxSubgroupSize * 2}),
        Exception);
  }
  if (subgroup_props.maxSubgroupSize > 0 &&
      subgroup_props.maxSubgroupSize < 64) {
    EXPECT_THROW(Device(instance, info.physical_device, info.queue_family,
                        Device::Options{false, 64}),
                 Exception);
  }

  CommandPool pool(device);
  CommandBuffer cmd = pool.Allocate();
  cmd.Begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
  cmd.End();
  Fence fence(device);
  VkCommandBuffer cmd_handle = cmd.Get();
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd_handle;
  VK_CHECK(
      device.Dispatch().vkQueueSubmit(device.Queue(), 1, &submit, fence.Get()));
  fence.Wait(2'000'000'000ULL);
  EXPECT_EQ(fence.Status(), VK_SUCCESS);
  fence.Reset();
  EXPECT_EQ(fence.Status(), VK_NOT_READY);
  EXPECT_THROW(fence.Wait(1'000'000ULL), Exception);
  Fence moved_fence(std::move(fence));
  EXPECT_EQ(fence.Get(), VK_NULL_HANDLE);
  EXPECT_NE(moved_fence.Get(), VK_NULL_HANDLE);
  Fence signaled(device, VK_FENCE_CREATE_SIGNALED_BIT);
  EXPECT_EQ(signaled.Status(), VK_SUCCESS);
  EXPECT_NO_THROW(signaled.Wait(0));
  signaled.Reset();
  EXPECT_EQ(signaled.Status(), VK_NOT_READY);
  EXPECT_THROW(signaled.Wait(0), Exception);
  CommandBuffer moved_cmd(std::move(cmd));
  EXPECT_EQ(cmd.Get(), VK_NULL_HANDLE);
  EXPECT_NE(moved_cmd.Get(), VK_NULL_HANDLE);
  moved_cmd.Reset();

  TimelineSemaphore semaphore(device);
  EXPECT_EQ(semaphore.Value(), 0u);
  semaphore.Signal(1);
  semaphore.Wait(1, 2'000'000'000ULL);
  EXPECT_EQ(semaphore.Value(), 1u);
  EXPECT_THROW(semaphore.Wait(2, 1'000'000ULL), Exception);
  TimelineSemaphore moved_semaphore(std::move(semaphore));
  EXPECT_EQ(semaphore.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(moved_semaphore.Value(), 1u);
  TimelineSemaphore assigned(device);
  assigned = std::move(moved_semaphore);
  EXPECT_EQ(moved_semaphore.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(assigned.Value(), 1u);

  Buffer buffer(
      device, 4096,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  const VkMemoryRequirements requirements = buffer.MemoryRequirements();
  EXPECT_GT(requirements.size, 0u);
  const uint32_t memory_type = device.FindMemoryType(
      requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  DeviceMemory memory(device, requirements.size, memory_type);
  buffer.Bind(memory.Get(), 0);
  void* mapped = memory.Map();
  ASSERT_NE(mapped, nullptr);
  std::memset(mapped, 0x5a, static_cast<size_t>(requirements.size));
  memory.Unmap();
  EXPECT_EQ(memory.Mapped(), nullptr);
  DeviceMemory moved_memory(std::move(memory));
  EXPECT_EQ(memory.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(moved_memory.Size(), requirements.size);
  Buffer moved_buffer(std::move(buffer));
  EXPECT_EQ(buffer.Get(), VK_NULL_HANDLE);
  EXPECT_EQ(moved_buffer.Size(), 4096u);

  std::vector<VkDescriptorSetLayoutBinding> bindings;
  for (uint32_t i = 0; i < 3; ++i) {
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = i;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings.push_back(binding);
  }
  DescriptorSetLayout set_layout(device, bindings);
  auto expect_bad_push_range = [&](uint32_t offset, uint32_t size) {
    EXPECT_THROW(
        PipelineLayout(device, set_layout,
                       std::vector<VkPushConstantRange>{
                           {VK_SHADER_STAGE_COMPUTE_BIT, offset, size}}),
        Exception);
  };
  expect_bad_push_range(0, 0);
  expect_bad_push_range(2, 4);
  expect_bad_push_range(0, 2);
  expect_bad_push_range(128, 4);
  expect_bad_push_range(124, 8);
  expect_bad_push_range(0xFFFFFFFCu, 8);
  DescriptorPool desc_pool(device, 4,
                           {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12}});
  DescriptorPool moved_pool(std::move(desc_pool));
  EXPECT_EQ(desc_pool.Get(), VK_NULL_HANDLE);
  DescriptorSet set = moved_pool.Allocate(set_layout);
  EXPECT_NE(set.Get(), VK_NULL_HANDLE);
  set.WriteStorageBuffer(0, moved_buffer.Get(), 0, 256);
  DescriptorSet moved_set(std::move(set));
  EXPECT_EQ(set.Get(), VK_NULL_HANDLE);
  EXPECT_NE(moved_set.Get(), VK_NULL_HANDLE);

  ShaderModule shader(device, kExpandPlanesSpv,
                      sizeof(kExpandPlanesSpv) / sizeof(kExpandPlanesSpv[0]));
  EXPECT_NE(shader.Get(), VK_NULL_HANDLE);
  EXPECT_THROW(ShaderModule(device, kExpandPlanesSpv, 0), Exception);
  const uint32_t bad_magic[5] = {0, 0, 0, 0, 0};
  EXPECT_THROW(ShaderModule(device, bad_magic, 5), Exception);
  PipelineCache pipeline_cache(device);
  EXPECT_NE(pipeline_cache.Get(), VK_NULL_HANDLE);
  PipelineLayout pipeline_layout(
      device, set_layout,
      std::vector<VkPushConstantRange>{{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16}});
  EXPECT_THROW(Pipeline(device, pipeline_layout.Get(), pipeline_cache.Get(),
                        shader, "main", {}, nullptr, 0, 3),
               Exception);
  Pipeline pipeline(device, pipeline_layout.Get(), pipeline_cache.Get(),
                    shader);
  EXPECT_NE(pipeline.Get(), VK_NULL_HANDLE);
  EXPECT_THROW(Pipeline(device, pipeline_layout.Get(), pipeline_cache.Get(),
                        shader, nullptr),
               Exception);
  const std::vector<VkSpecializationMapEntry> spec_entries = {{0, 0, 4}};
  EXPECT_THROW(Pipeline(device, pipeline_layout.Get(), pipeline_cache.Get(),
                        shader, "main", spec_entries, nullptr, 4),
               Exception);

  uint32_t chosen_subgroup_size = 0;
  if (device.HasSubgroupSizeControl() &&
      (subgroup_props.requiredSubgroupSizeStages &
       VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
    for (uint32_t candidate : {8u, 16u, 32u}) {
      if (candidate >= subgroup_props.minSubgroupSize &&
          candidate <= subgroup_props.maxSubgroupSize) {
        chosen_subgroup_size = candidate;
        break;
      }
    }
  }
  if (chosen_subgroup_size != 0) {
    const uint32_t too_large = subgroup_props.maxSubgroupSize * 2;
    EXPECT_THROW(Pipeline(device, pipeline_layout.Get(), pipeline_cache.Get(),
                          shader, "main", {}, nullptr, 0, too_large),
                 Exception);
    if (device.HasComputeFullSubgroups()) {
      Pipeline full_pipeline(device, pipeline_layout.Get(),
                             pipeline_cache.Get(), shader, "main", {}, nullptr,
                             0, chosen_subgroup_size, true);
      EXPECT_NE(full_pipeline.Get(), VK_NULL_HANDLE);
    } else {
      EXPECT_THROW(
          Pipeline(device, pipeline_layout.Get(), pipeline_cache.Get(), shader,
                   "main", {}, nullptr, 0, chosen_subgroup_size, true),
          Exception);
    }
    Pipeline opt_out_pipeline(device, pipeline_layout.Get(),
                              pipeline_cache.Get(), shader, "main", {}, nullptr,
                              0, chosen_subgroup_size, false);
    EXPECT_NE(opt_out_pipeline.Get(), VK_NULL_HANDLE);
    Device subgroup_device(instance, info.physical_device, info.queue_family,
                           Device::Options{false, chosen_subgroup_size});
    EXPECT_NE(subgroup_device.Get(), VK_NULL_HANDLE);
    DescriptorSetLayout subgroup_set_layout(subgroup_device, bindings);
    ShaderModule subgroup_shader(
        subgroup_device, kExpandPlanesSpv,
        sizeof(kExpandPlanesSpv) / sizeof(kExpandPlanesSpv[0]));
    PipelineCache subgroup_cache(subgroup_device);
    PipelineLayout subgroup_pipeline_layout(
        subgroup_device, subgroup_set_layout,
        std::vector<VkPushConstantRange>{{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16}});
    Pipeline subgroup_pipeline(subgroup_device, subgroup_pipeline_layout.Get(),
                               subgroup_cache.Get(), subgroup_shader, "main",
                               {}, nullptr, 0, chosen_subgroup_size,
                               subgroup_device.HasComputeFullSubgroups());
    EXPECT_NE(subgroup_pipeline.Get(), VK_NULL_HANDLE);
    subgroup_device.WaitIdle();
  }
  device.WaitIdle();
  EXPECT_EQ(device.IsCpu(),
            device.Properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
  static_cast<void>(device.ComputeUnitCount());
}

TEST(VulkanCommonTest, ComputeDefaultOptBatchMatchesDeviceAndVendorCoreCount) {
  // Software CPU Vulkan devices (e.g. lavapipe/SwiftShader) default to 47
  // regardless of any reported core count, matching SYCL's CPU default.
  EXPECT_EQ(ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_CPU, 0, 1, 256), 47);
  EXPECT_EQ(ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_CPU, 128, 1, 256),
            47);
  EXPECT_EQ(ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_CPU, 0, 1, 32), 32);

  // Vendor-reported SM / CU / ARM shader core counts use 1x compute units.
  EXPECT_EQ(
      ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 60, 1, 256),
      60);
  EXPECT_EQ(ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 8, 1,
                                   256),
            8);
  EXPECT_EQ(
      ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 512, 1, 256),
      256);
  EXPECT_EQ(ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 2, 4,
                                   256),
            4);

  // Unknown core count (e.g. Intel Iris Xe / Qualcomm Adreno) falls back to 80.
  EXPECT_EQ(ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, 0, 1,
                                   256),
            80);
  EXPECT_EQ(
      ComputeDefaultOptBatch(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, 0, 1, 64),
      64);
}

}  // namespace
}  // namespace vulkan_backend
}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
