#pragma once
// [TAG_DSV41_KV_SHADER] Require an isolated software ICD unless built for DSV41_KV_TEST_RADV.
// Each invocation is a standalone submission with host-visible coherent buffers.
#include <vulkan/vulkan.h>
#include <unistd.h>

#define VK_OK(call) do { VkResult result = (call); REQUIRE(result == VK_SUCCESS); } while (0)
#ifdef DSV41_KV_TEST_RADV
#include "dsv41-kv-radv.h"
#endif
#line 8
struct runner {
    VkInstance instance{};
    VkDevice device{};
    VkQueue queue{};
    VkDescriptorSetLayout sets{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    VkPipeline pipes[4]{};
    VkCommandPool cmds{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    struct allocation {
        VkBuffer buffer{};
        VkDeviceMemory memory{};
        uint * ptr = nullptr;
    } mem[4];
    static constexpr uint margin=64;
    static constexpr size_t bytes=(capacity+2*margin)*sizeof(uint);
    unsigned long long elapsed[4]{};
    uint count[4]{};

    runner() {
#ifdef DSV41_KV_TEST_RADV
        kv_radv::require_environment();
#else
#line 31
        const char * icd=std::getenv("VK_DRIVER_FILES");
        REQUIRE(icd && !std::strcmp(icd,"/usr/share/vulkan/icd.d/lvp_icd.json"));
        REQUIRE(!std::getenv("VK_ICD_FILENAMES") && !std::getenv("VK_ADD_DRIVER_FILES"));
        REQUIRE(access("/dev/dri", F_OK) != 0 && access("/dev/kfd", F_OK) != 0 && access("/dev/nvidiactl", F_OK) != 0);
#endif
#line 35
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion=VK_API_VERSION_1_2;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        VK_OK(vkCreateInstance(&ci,nullptr,&instance));
        uint n=1;
        VkPhysicalDevice gpu{};
        VK_OK(vkEnumeratePhysicalDevices(instance,&n,&gpu));
        REQUIRE(n==1);
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext=&driver;
        vkGetPhysicalDeviceProperties2(gpu,&props);
        const auto & dev=props.properties;
#ifdef DSV41_KV_TEST_RADV
        kv_radv::identify(gpu, driver.driverID, dev, bytes, sizeof(uint)*margin);
#else
#line 49
        REQUIRE(driver.driverID==VK_DRIVER_ID_MESA_LLVMPIPE && dev.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU);
        REQUIRE(dev.apiVersion>=VK_API_VERSION_1_2 && dev.limits.maxStorageBufferRange>=bytes &&
                dev.limits.maxComputeWorkGroupInvocations>=64 && dev.limits.maxComputeWorkGroupSize[0]>=64 &&
                sizeof(uint)*margin % dev.limits.minStorageBufferOffsetAlignment == 0);
        std::printf("software=llvmpipe api=%u driver=%u\n",dev.apiVersion,dev.driverVersion);
#endif
#line 54
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&n,families.data());
        uint family=0;
        while (family<n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        REQUIRE(family<n);
        float priority=1.0f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.queueCreateInfoCount=1; dc.pQueueCreateInfos=&qi;
        VK_OK(vkCreateDevice(gpu,&dc,nullptr,&device));
        vkGetDeviceQueue(device,family,0,&queue);
        VkPhysicalDeviceMemoryProperties types{};
        vkGetPhysicalDeviceMemoryProperties(gpu,&types);
        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint j=0; j<4; ++j) {
            bindings[j]={j,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size=bytes; bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bc.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
            auto & m=mem[j];
            VK_OK(vkCreateBuffer(device,&bc,nullptr,&m.buffer));
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device,m.buffer,&req);
#ifdef DSV41_KV_TEST_RADV
            const uint idx=kv_radv::memory_type(types, req, bytes);
#else
#line 78
            uint idx=0;
            constexpr uint flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            while (idx<types.memoryTypeCount && (!(req.memoryTypeBits & (1u<<idx)) ||
                   (types.memoryTypes[idx].propertyFlags & flags)!=flags)) ++idx;
            REQUIRE(idx<types.memoryTypeCount && req.size<=2*bytes);
#endif
#line 83
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize=req.size; ai.memoryTypeIndex=idx;
            VK_OK(vkAllocateMemory(device,&ai,nullptr,&m.memory));
            VK_OK(vkBindBufferMemory(device,m.buffer,m.memory,0));
            void * ptr=nullptr;
            VK_OK(vkMapMemory(device,m.memory,0,bytes,0,&ptr));
            m.ptr=static_cast<uint *>(ptr);
#ifdef DSV41_KV_TEST_RADV
            REQUIRE(m.ptr);
            std::printf("buffer=%u bytes=%zu req=%llu mask=%u type=%u flags=%u\n", j, bytes,
                        (unsigned long long) req.size, req.memoryTypeBits, idx, types.memoryTypes[idx].propertyFlags);
#endif
#line 90
        }
        VkDescriptorSetLayoutCreateInfo sc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sc.bindingCount=4; sc.pBindings=bindings;
        VK_OK(vkCreateDescriptorSetLayout(device,&sc,nullptr,&sets));
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4};
        VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pc.maxSets=1; pc.poolSizeCount=1; pc.pPoolSizes=&size;
        VK_OK(vkCreateDescriptorPool(device,&pc,nullptr,&pool));
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool=pool; alloc.descriptorSetCount=1; alloc.pSetLayouts=&sets;
        VK_OK(vkAllocateDescriptorSets(device,&alloc,&set));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params)};
        VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lc.setLayoutCount=1; lc.pSetLayouts=&sets; lc.pushConstantRangeCount=1; lc.pPushConstantRanges=&range;
        VK_OK(vkCreatePipelineLayout(device,&lc,nullptr,&layout));
#ifndef DSV41_KV_TEST_RADV
        const char * names[]={"pack.spv","score.spv","gather.spv","topk.spv"};
#endif
        for (uint j=0; j<4; ++j) {
#ifdef DSV41_KV_TEST_RADV
            VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mc.codeSize=kv_radv::modules[j].bytes; mc.pCode=kv_radv::modules[j].code;
#else
#line 107
            FILE * f=std::fopen(names[j],"rb");
            REQUIRE(f && !std::fseek(f,0,SEEK_END));
            const long len=std::ftell(f);
            REQUIRE(len>20 && len<=131072 && len%4==0 && !std::fseek(f,0,SEEK_SET));
            words spv(len/4);
            REQUIRE(std::fread(spv.data(),4,spv.size(),f)==spv.size() && !std::fclose(f) && spv[0]==0x07230203u);
            VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mc.codeSize=len; mc.pCode=spv.data();
#endif
#line 115
            VkShaderModule module{};
            VK_OK(vkCreateShaderModule(device,&mc,nullptr,&module));
            VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cp.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; cp.stage.module=module; cp.stage.pName="main";
            cp.layout=layout;
            VK_OK(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&cp,nullptr,&pipes[j]));
            vkDestroyShaderModule(device,module,nullptr);
        }
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex=family; cp.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_OK(vkCreateCommandPool(device,&cp,nullptr,&cmds));
        VkCommandBufferAllocateInfo ac{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ac.commandPool=cmds; ac.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ac.commandBufferCount=1;
        VK_OK(vkAllocateCommandBuffers(device,&ac,&cmd));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_OK(vkCreateFence(device,&fc,nullptr,&fence));
    }

    void submit(op which, const params & p, buffers & b) {
        words * arrays[4]={&b.src,&b.cache,&b.aux,&b.dst};
        VK_OK(vkResetCommandBuffer(cmd,0));
        VK_OK(vkResetFences(device,1,&fence));
        for (uint j=0; j<4; ++j) {
            auto & a=*arrays[j];
            auto & m=mem[j];
            REQUIRE(!a.empty() && a.size()<=capacity);
            std::fill_n(m.ptr,bytes/4,guard);
            std::copy(a.begin(),a.end(),m.ptr+margin);
            VkDescriptorBufferInfo buf{m.buffer,margin*4,a.size()*4};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet=set; write.dstBinding=j; write.descriptorCount=1;
            write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo=&buf;
            vkUpdateDescriptorSets(device,1,&write,0,nullptr);
        }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_OK(vkBeginCommandBuffer(cmd,&begin));
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        bar.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;
        bar.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&bar,0,nullptr,0,nullptr);
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipes[which]);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&p);
        // Deliberately include a spare workgroup along each dispatched dimension.
        uint cols=which==PACK ? p.rows+p.tokens*p.heads : which==SCORE ? p.rows : which==TOPK ? 1u : p.picks;
        vkCmdDispatch(cmd,cols+1,which==PACK ? 1 : p.tokens+1,1);
        bar.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&bar,0,nullptr,0,nullptr);
        VK_OK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1; si.pCommandBuffers=&cmd;
        auto t=std::chrono::steady_clock::now();
        VK_OK(vkQueueSubmit(queue,1,&si,fence));
        VK_OK(vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull));
        elapsed[which]+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t).count();
        ++count[which];
        for (uint j=0; j<4; ++j) {
            auto & a=*arrays[j];
            const auto * raw=mem[j].ptr;
            auto intact=[](uint w){return w==guard;};
            REQUIRE(std::all_of(raw,raw+margin,intact));
            REQUIRE(std::all_of(raw+margin+a.size(),raw+bytes/4,intact));
            if (j==3 || (j==1 && which==PACK) || (j==2 && which==TOPK)) std::copy_n(raw+margin,a.size(),a.begin());
            else REQUIRE(std::equal(a.begin(),a.end(),raw+margin));
        }
    }

    void finish() {
        REQUIRE(count[0]==32 && count[1]==28 && count[2]==24 && count[3]==16);
        for (uint j=0; j<4; ++j)
            std::printf("op=%u calls=%u submit_wait_ns=%llu\n",j,count[j],elapsed[j]);
        vkDestroyFence(device,fence,nullptr);
        vkDestroyCommandPool(device,cmds,nullptr);
        for (auto pipe:pipes) vkDestroyPipeline(device,pipe,nullptr);
        vkDestroyPipelineLayout(device,layout,nullptr);
        vkDestroyDescriptorPool(device,pool,nullptr);
        vkDestroyDescriptorSetLayout(device,sets,nullptr);
        for (auto & b:mem) {
            vkUnmapMemory(device,b.memory);
            vkDestroyBuffer(device,b.buffer,nullptr);
            vkFreeMemory(device,b.memory,nullptr);
        }
        vkDestroyDevice(device,nullptr);
        vkDestroyInstance(instance,nullptr);
    }
};
