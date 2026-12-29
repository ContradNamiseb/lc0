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

#include "vulkan_loader.h"

#include <string>
#include <vector>

#include "utils/exception.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace lczero {
namespace vulkan_backend {

namespace {

std::vector<std::string> DefaultLibraryNames() {
#if defined(_WIN32)
  return {"vulkan-1.dll"};
#elif defined(__ANDROID__)
  return {"libvulkan.so"};
#elif defined(__APPLE__)
  return {"libvulkan.1.dylib", "libvulkan.dylib"};
#else
  return {"libvulkan.so.1", "libvulkan.so"};
#endif
}

}  // namespace

VulkanLoader& VulkanLoader::Get() {
  // Intentionally leaked: VulkanRuntime and per-device objects may still hold
  // dispatch pointers loaded from this module during static destruction.
  static VulkanLoader* loader = new VulkanLoader();
  return *loader;
}

VulkanLoader::VulkanLoader() : VulkanLoader(DefaultLibraryNames()) {}

VulkanLoader::VulkanLoader(const std::vector<std::string>& library_names) {
  std::string last_error = "No Vulkan loader library names were provided.";
  for (const std::string& name : library_names) {
    if (name.empty()) continue;
    std::string open_error;
    if (!OpenLibrary(name, &open_error)) {
      last_error = open_error;
      continue;
    }

    auto get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        LoadSymbol("vkGetInstanceProcAddr"));
    if (get_instance_proc_addr == nullptr) {
      last_error =
          "Vulkan entry point not found: vkGetInstanceProcAddr in " + name;
      UnloadLibrary();
      continue;
    }
    vkGetInstanceProcAddr = get_instance_proc_addr;

    bool ok = true;
    std::string missing;
#define LC0_LOAD_GLOBAL(name)                        \
  name = reinterpret_cast<PFN_##name>(               \
      vkGetInstanceProcAddr(VK_NULL_HANDLE, #name)); \
  if (name == nullptr && ok) {                       \
    ok = false;                                      \
    missing = #name;                                 \
  }
    LC0_VULKAN_GLOBAL_FUNCTIONS(LC0_LOAD_GLOBAL)
#undef LC0_LOAD_GLOBAL
    if (!ok) {
      last_error = "Vulkan entry point not found: " + missing;
      ClearFunctions();
      UnloadLibrary();
      continue;
    }

    // Optional since Vulkan 1.0 loaders do not export it; ApiVersion() then
    // falls back to 1.0.
    vkEnumerateInstanceVersion =
        reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(
            VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));

    loaded_ = true;
    error_.clear();
    return;
  }
  if (library_ != nullptr) UnloadLibrary();
  ClearFunctions();
  loaded_ = false;
  error_ = last_error;
}

VulkanLoader::~VulkanLoader() noexcept { UnloadLibrary(); }

bool VulkanLoader::OpenLibrary(const std::string& name, std::string* error) {
#if defined(_WIN32)
  HMODULE module = LoadLibraryA(name.c_str());
  if (module == nullptr) {
    const DWORD err = GetLastError();
    *error = "Vulkan loader (" + name + ") not found (GetLastError=" +
             std::to_string(static_cast<unsigned long>(err)) + ").";
    return false;
  }
  library_ = reinterpret_cast<void*>(module);
#else
  void* handle = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* dl_error = dlerror();
    *error = "Vulkan loader (" + name + ") not found (" +
             (dl_error != nullptr ? dl_error : "unknown error") + ").";
    return false;
  }
  library_ = handle;
#endif
  return true;
}

void VulkanLoader::UnloadLibrary() noexcept {
  if (library_ == nullptr) return;
#if defined(_WIN32)
  FreeLibrary(reinterpret_cast<HMODULE>(library_));
#else
  dlclose(library_);
#endif
  library_ = nullptr;
}

void* VulkanLoader::LoadSymbol(const char* name) const {
#if defined(_WIN32)
  return reinterpret_cast<void*>(
      GetProcAddress(reinterpret_cast<HMODULE>(library_), name));
#else
  return dlsym(library_, name);
#endif
}

void VulkanLoader::ClearFunctions() noexcept {
  vkGetInstanceProcAddr = nullptr;
  vkEnumerateInstanceVersion = nullptr;
#define LC0_CLEAR_GLOBAL(name) name = nullptr;
  LC0_VULKAN_GLOBAL_FUNCTIONS(LC0_CLEAR_GLOBAL)
#undef LC0_CLEAR_GLOBAL
}

uint32_t VulkanLoader::ApiVersion() const {
  if (!loaded_) return 0;
  if (vkEnumerateInstanceVersion == nullptr) return VK_API_VERSION_1_0;
  uint32_t version = VK_API_VERSION_1_0;
  const VkResult result = vkEnumerateInstanceVersion(&version);
  if (result != VK_SUCCESS) return VK_API_VERSION_1_0;
  return version;
}

void VulkanLoader::LoadInstance(VkInstance instance, InstanceDispatch* dispatch,
                                bool enable_debug_utils) const {
  if (!loaded_) throw Exception(error_);
  if (instance == VK_NULL_HANDLE || dispatch == nullptr) {
    throw Exception("Cannot load Vulkan instance dispatch table.");
  }
  InstanceDispatch loaded_dispatch;
#define LC0_LOAD_INSTANCE(name)                                             \
  loaded_dispatch.name =                                                    \
      reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name)); \
  if (loaded_dispatch.name == nullptr) {                                    \
    throw Exception(std::string("Vulkan entry point not found: ") + #name); \
  }
  LC0_VULKAN_INSTANCE_FUNCTIONS(LC0_LOAD_INSTANCE)
#undef LC0_LOAD_INSTANCE
  if (enable_debug_utils) {
#define LC0_LOAD_DEBUG_UTILS(name)                                          \
  loaded_dispatch.name =                                                    \
      reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name)); \
  if (loaded_dispatch.name == nullptr) {                                    \
    throw Exception(std::string("Vulkan entry point not found: ") + #name); \
  }
    LC0_VULKAN_DEBUG_UTILS_FUNCTIONS(LC0_LOAD_DEBUG_UTILS)
#undef LC0_LOAD_DEBUG_UTILS
  }
  *dispatch = loaded_dispatch;
}

void VulkanLoader::LoadDevice(const InstanceDispatch& instance_dispatch,
                              VkDevice device, DeviceDispatch* dispatch) const {
  if (!loaded_) throw Exception(error_);
  if (device == VK_NULL_HANDLE || dispatch == nullptr) {
    throw Exception("Cannot load Vulkan device dispatch table.");
  }
  if (instance_dispatch.vkGetDeviceProcAddr == nullptr) {
    throw Exception("Vulkan entry point not loaded: vkGetDeviceProcAddr");
  }
  DeviceDispatch loaded_dispatch;
  loaded_dispatch.vkDestroyDevice = instance_dispatch.vkDestroyDevice;
  if (loaded_dispatch.vkDestroyDevice == nullptr) {
    throw Exception("Vulkan entry point not loaded: vkDestroyDevice");
  }
#define LC0_LOAD_DEVICE(name)                                               \
  loaded_dispatch.name = reinterpret_cast<PFN_##name>(                      \
      instance_dispatch.vkGetDeviceProcAddr(device, #name));                \
  if (loaded_dispatch.name == nullptr) {                                    \
    throw Exception(std::string("Vulkan entry point not found: ") + #name); \
  }
  LC0_VULKAN_DEVICE_FUNCTIONS(LC0_LOAD_DEVICE)
#undef LC0_LOAD_DEVICE
#define LC0_LOAD_OPT_DEVICE(name, khr_name)                                   \
  loaded_dispatch.name = reinterpret_cast<PFN_##name>(                        \
      instance_dispatch.vkGetDeviceProcAddr(device, #name));                  \
  if (loaded_dispatch.name == nullptr) {                                      \
    loaded_dispatch.name = reinterpret_cast<PFN_##name>(                      \
        instance_dispatch.vkGetDeviceProcAddr(device, #khr_name));            \
  }
  LC0_VULKAN_OPTIONAL_DEVICE_FUNCTIONS(LC0_LOAD_OPT_DEVICE)
#undef LC0_LOAD_OPT_DEVICE
  *dispatch = loaded_dispatch;
}

}  // namespace vulkan_backend
}  // namespace lczero
