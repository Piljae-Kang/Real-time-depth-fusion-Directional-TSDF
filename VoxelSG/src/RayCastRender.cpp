#include "../include/RayCastRender.h"
#include "../include/VoxelScene.h"
#include "../include/CUDAHashRef.h"
#include "../include/globalPramasConfig.h"
#include "../include/CUDAHashData.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <filesystem>
#include <limits>
#include <cmath>
#include <algorithm>


#define RAY_DEBUG


namespace fs = std::filesystem;

namespace {
/** Same convention as RayCastRender.cu: R*(0,0,1) at indices 2,6,10; use -forward for view-facing slab bin. */
int requiredHashDirBinFromCameraPose(const float* m16) {
    if (!m16) return -1;
    float fx = m16[2], fy = m16[6], fz = m16[10];
    double len = std::sqrt((double)fx * fx + (double)fy * fy + (double)fz * fz);
    if (len < 1e-8) return -1;
    fx = (float)(-fx / len);
    fy = (float)(-fy / len);
    fz = (float)(-fz / len);
    float ax = std::fabs(fx), ay = std::fabs(fy), az = std::fabs(fz);
    unsigned char b;
    if (ax >= ay && ax >= az) b = (fx >= 0.0f) ? 0u : 1u;
    else if (ay >= ax && ay >= az) b = (fy >= 0.0f) ? 2u : 3u;
    else b = (fz >= 0.0f) ? 4u : 5u;
    return (int)b;
}
} // namespace

// Forward declaration of CUDA types
struct float3;
struct float4;
struct uchar3;
struct int3;

// CUDA kernel declaration (external)
extern "C" void rayCastRenderCUDA(CUDAHashRef& hashData, int width, int height,
                                   float* d_depth, float4* d_depth4, float4* d_colors, float4* d_normals,
                                   float3 cameraPos, float* cameraTransform, float fx, float fy, float cx, float cy,
                                   float minDepth, float maxDepth, float voxelSize,
                                   int numBuckets, int bucketSize, int totalHashSize);

extern "C" void extractSurfacePointsCUDA(
    const CUDAHashRef& hashData,
    const Params& params,
    float minSDF,
    float maxSDF,
    unsigned int minWeight,
    float4* d_outputPositions,
    float4* d_outputColors,
    float4* d_outputNormals,
    int maxPoints,
    int* d_pointCount,
    int requiredHashDirBin,
    const int3* d_spatialWinKeys,
    const unsigned char* d_spatialWinDirs,
    int numSpatialWin,
    int useSpatialRepDir
);

/**
 * Constructor
 */
RayCastRender::RayCastRender()
    : m_isAllocated(false)
    , m_width(0)
    , m_height(0)
    , m_d_outputDepth(nullptr)
    , m_d_outputColor(nullptr)
    , m_d_outputNormal(nullptr)
    , m_d_outputPosition(nullptr)
    , m_d_extractedPositions(nullptr)
    , m_d_extractedColors(nullptr)
    , m_d_extractedNormals(nullptr)
    , m_d_extractedCount(nullptr)
    , m_maxExtractedPoints(10000000)  // 10M points max
    , m_numExtractedPoints(0)
{
}

/**
 * Destructor
 */
RayCastRender::~RayCastRender() {
    if (m_isAllocated) {
        cudaFree(m_d_outputDepth);
        cudaFree(m_d_outputColor);
        cudaFree(m_d_outputNormal);
        cudaFree(m_d_outputPosition);
    }
    
    // Free extracted points buffers
    if (m_d_extractedPositions) cudaFree(m_d_extractedPositions);
    if (m_d_extractedColors) cudaFree(m_d_extractedColors);
    if (m_d_extractedNormals) cudaFree(m_d_extractedNormals);
    if (m_d_extractedCount) cudaFree(m_d_extractedCount);
}

/**
 * Initialize renderer with output size
 */
bool RayCastRender::initialize(int width, int height) {
    if (m_isAllocated) {
        std::cerr << "RayCastRender: Already initialized!" << std::endl;
        return false;
    }
    
    m_width = width;
    m_height = height;
    
    size_t bufferSize = width * height * sizeof(float4);
    
    // Allocate GPU buffers
    cudaError_t err1 = cudaMalloc(&m_d_outputDepth, width * height * sizeof(float));
    cudaError_t err2 = cudaMalloc(&m_d_outputColor, bufferSize);
    cudaError_t err3 = cudaMalloc(&m_d_outputNormal, bufferSize);
    cudaError_t err4 = cudaMalloc(&m_d_outputPosition, bufferSize);
    
    if (err1 != cudaSuccess || err2 != cudaSuccess || err3 != cudaSuccess || err4 != cudaSuccess) {
        std::cerr << "RayCastRender: Failed to allocate GPU memory!" << std::endl;
        if (m_d_outputDepth) cudaFree(m_d_outputDepth);
        if (m_d_outputColor) cudaFree(m_d_outputColor);
        if (m_d_outputNormal) cudaFree(m_d_outputNormal);
        if (m_d_outputPosition) cudaFree(m_d_outputPosition);
        return false;
    }
    
    m_isAllocated = true;
    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender: Initialized with size " << width << "x" << height << std::endl;
    }

    return true;
}

/**
 * Render SDF using ray casting
 */
void RayCastRender::render(const VoxelScene* voxelScene,
                           float3 cameraPos,
                           float* cameraTransform,
                           float fx, float fy, float cx, float cy,
                           float minDepth, float maxDepth) {
    if (!m_isAllocated) {
        std::cerr << "RayCastRender: Not initialized!" << std::endl;
        return;
    }
    
    if (!voxelScene || !voxelScene->isAllocated()) {
        std::cerr << "RayCastRender: Invalid voxel scene!" << std::endl;
        return;
    }
    
    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender: Starting ray cast rendering..." << std::endl;
        std::cout << "  Output size: " << m_width << "x" << m_height << std::endl;
        std::cout << "  Depth range: [" << minDepth << ", " << maxDepth << "]" << std::endl;
    }

    // Get hash data and params from VoxelScene
    CUDAHashRef hashData = voxelScene->getHashData();
    const Params& params = voxelScene->getParams();
    
    // Call CUDA kernel
    float voxelSize = GlobalParamsConfig::get().g_SDFVoxelSize;
    
    rayCastRenderCUDA(
        hashData,
        m_width,
        m_height,
        (float*)m_d_outputDepth,
        m_d_outputPosition,
        m_d_outputColor,
        m_d_outputNormal,
        cameraPos,
        cameraTransform,
        fx, fy, cx, cy,
        minDepth,
        maxDepth,
        voxelSize,
        params.hashSlotNum, params.slotSize, params.totalHashSize
    );
    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender: Ray cast rendering completed!" << std::endl;
    }

#ifdef RAY_DEBUG










#endif



}

/**
 * Download rendered results from GPU
 */
void RayCastRender::downloadResults(float4* h_outputDepth,
                                    float4* h_outputColor,
                                    float4* h_outputNormal) {
    if (!m_isAllocated) {
        std::cerr << "RayCastRender: Not initialized!" << std::endl;
        return;
    }
    
    size_t bufferSize = m_width * m_height * sizeof(float4);
    
    // Download depth as float first, then convert to float4
    float* h_depthFloat = new float[m_width * m_height];
    cudaMemcpy(h_depthFloat, m_d_outputDepth, m_width * m_height * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Convert to float4
    for (int i = 0; i < m_width * m_height; i++) {
        h_outputDepth[i] = make_float4(h_depthFloat[i], h_depthFloat[i], h_depthFloat[i], 1.0f);
    }
    delete[] h_depthFloat;
    
    cudaError_t err2 = cudaMemcpy(h_outputColor, m_d_outputColor, bufferSize, cudaMemcpyDeviceToHost);
    cudaError_t err3 = cudaMemcpy(h_outputNormal, m_d_outputNormal, bufferSize, cudaMemcpyDeviceToHost);
    
    if (err2 != cudaSuccess || err3 != cudaSuccess) {
        std::cerr << "RayCastRender: Failed to download results!" << std::endl;
    }
}

void RayCastRender::downloadDepthFloat(float* h_outputDepthFloat) {
    if (!m_isAllocated || h_outputDepthFloat == nullptr) return;
    cudaMemcpy(h_outputDepthFloat, m_d_outputDepth, m_width * m_height * sizeof(float), cudaMemcpyDeviceToHost);
}

bool RayCastRender::savePointCloudPLY(const std::string& filePath) {
    if (!m_isAllocated) {
        std::cerr << "RayCastRender: Not initialized!" << std::endl;
        return false;
    }

    size_t pixelCount = static_cast<size_t>(m_width) * static_cast<size_t>(m_height);
    std::vector<float4> h_positions(pixelCount);
    std::vector<float4> h_colors(pixelCount);
    std::vector<float> h_depth(pixelCount);

    cudaError_t errPos = cudaMemcpy(h_positions.data(), m_d_outputPosition, pixelCount * sizeof(float4), cudaMemcpyDeviceToHost);
    cudaError_t errCol = cudaMemcpy(h_colors.data(), m_d_outputColor, pixelCount * sizeof(float4), cudaMemcpyDeviceToHost);
    cudaError_t errDepth = cudaMemcpy(h_depth.data(), m_d_outputDepth, pixelCount * sizeof(float), cudaMemcpyDeviceToHost);

    if (errPos != cudaSuccess || errCol != cudaSuccess || errDepth != cudaSuccess) {
        std::cerr << "RayCastRender: Failed to download point cloud buffers!" << std::endl;
        return false;
    }

    auto isValidPoint = [](const float4& p, float depthValue) {
        constexpr float kInvalidThreshold = 1e9f;
        return std::isfinite(depthValue) &&
               depthValue > 0.0f &&
               std::fabs(depthValue) < kInvalidThreshold &&
               std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    };

    size_t validCount = 0;
    for (size_t idx = 0; idx < pixelCount; ++idx) {
        if (isValidPoint(h_positions[idx], h_depth[idx])) {
            ++validCount;
        }
    }

    if (validCount == 0) {
        std::cerr << "RayCastRender: No valid raycast points to export." << std::endl;
        return false;
    }

    fs::path outPath(filePath);
    if (!outPath.has_parent_path()) {
        // nothing
    } else {
        fs::create_directories(outPath.parent_path());
    }

    std::ofstream ofs(outPath);
    if (!ofs) {
        std::cerr << "RayCastRender: Failed to open " << outPath << " for writing." << std::endl;
        return false;
    }

    ofs << "ply\nformat ascii 1.0\n";
    ofs << "comment Generated by RayCastRender\n";
    ofs << "element vertex " << validCount << "\n";
    ofs << "property float x\nproperty float y\nproperty float z\n";
    ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    ofs << "end_header\n";

    auto toColorChannel = [](float v) -> int {
        if (!std::isfinite(v)) return 255;
        v = std::min(std::max(v, 0.0f), 1.0f);
        return static_cast<int>(v * 255.0f + 0.5f);
    };

    for (size_t idx = 0; idx < pixelCount; ++idx) {
        const auto& pos = h_positions[idx];
        if (!isValidPoint(pos, h_depth[idx])) continue;

        const auto& col = h_colors[idx];
        int r = toColorChannel(col.x);
        int g = toColorChannel(col.y);
        int b = toColorChannel(col.z);

        ofs << pos.x << " " << pos.y << " " << pos.z << " "
            << r << " " << g << " " << b << "\n";
    }

    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender: Saved point cloud to " << outPath << " (" << validCount << " points)" << std::endl;
    }
    return true;
}

int RayCastRender::extractSurfacePointsWithRequiredBin(const VoxelScene* voxelScene,
                                                       int requiredHashDirBin,
                                                       float minSDF,
                                                       float maxSDF,
                                                       unsigned int minWeight,
                                                       bool useSpatialRepDir) {
    if (!voxelScene) {
        std::cerr << "RayCastRender::extractSurfacePointsWithRequiredBin: Invalid voxelScene!" << std::endl;
        return 0;
    }

    const CUDAHashRef& hashData = voxelScene->getHashData();
    const Params& params = voxelScene->getParams();

    if (!m_d_extractedPositions) {
        cudaError_t err1 = cudaMalloc(&m_d_extractedPositions, m_maxExtractedPoints * sizeof(float4));
        cudaError_t err2 = cudaMalloc(&m_d_extractedColors, m_maxExtractedPoints * sizeof(float4));
        cudaError_t err3 = cudaMalloc(&m_d_extractedNormals, m_maxExtractedPoints * sizeof(float4));
        cudaError_t err4 = cudaMalloc(&m_d_extractedCount, sizeof(int));

        if (err1 != cudaSuccess || err2 != cudaSuccess || err3 != cudaSuccess || err4 != cudaSuccess) {
            std::cerr << "RayCastRender::extractSurfacePoints: Failed to allocate GPU memory!" << std::endl;
            if (m_d_extractedPositions) cudaFree(m_d_extractedPositions);
            if (m_d_extractedColors) cudaFree(m_d_extractedColors);
            if (m_d_extractedNormals) cudaFree(m_d_extractedNormals);
            if (m_d_extractedCount) cudaFree(m_d_extractedCount);
            m_d_extractedPositions = nullptr;
            m_d_extractedColors = nullptr;
            m_d_extractedNormals = nullptr;
            m_d_extractedCount = nullptr;
            return 0;
        }
    }

    cudaMemset(m_d_extractedCount, 0, sizeof(int));

    const int3* d_winKeys = nullptr;
    const unsigned char* d_winDirs = nullptr;
    int nWin = 0;
#if VOXELSG_HASH_4D
    void* pWinK = nullptr;
    void* pWinD = nullptr;
    if (useSpatialRepDir && requiredHashDirBin < 0) {
        if (!buildSpatialWinningDirsForExtractionCUDA(hashData, params, &pWinK, &pWinD, &nWin)) {
            std::cerr << "RayCastRender::extractSurfacePointsWithRequiredBin: buildSpatialWinningDirsForExtractionCUDA failed\n";
            return 0;
        }
        d_winKeys = static_cast<const int3*>(pWinK);
        d_winDirs = static_cast<const unsigned char*>(pWinD);
    }
#endif

    extractSurfacePointsCUDA(
        hashData,
        params,
        minSDF,
        maxSDF,
        minWeight,
        m_d_extractedPositions,
        m_d_extractedColors,
        m_d_extractedNormals,
        m_maxExtractedPoints,
        m_d_extractedCount,
        requiredHashDirBin,
        d_winKeys,
        d_winDirs,
        nWin,
        (useSpatialRepDir && requiredHashDirBin < 0) ? 1 : 0);

#if VOXELSG_HASH_4D
    if (pWinK) cudaFree(pWinK);
    if (pWinD) cudaFree(pWinD);
#endif

    cudaMemcpy(&m_numExtractedPoints, m_d_extractedCount, sizeof(int), cudaMemcpyDeviceToHost);
    return m_numExtractedPoints;
}

/**
 * Extract surface points from voxel grid
 */
int RayCastRender::extractSurfacePoints(const VoxelScene* voxelScene,
                                        float minSDF,
                                        float maxSDF,
                                        unsigned int minWeight,
                                        const float* cameraPose4x4RowMajor) {
    if (!voxelScene) {
        std::cerr << "RayCastRender::extractSurfacePoints: Invalid voxelScene!" << std::endl;
        return 0;
    }

    int requiredHashDirBin = -1;
#if VOXELSG_HASH_4D
    requiredHashDirBin = requiredHashDirBinFromCameraPose(cameraPose4x4RowMajor);
#endif

#if VOXELSG_HASH_4D
    const bool useRep = (requiredHashDirBin < 0);
    int n = extractSurfacePointsWithRequiredBin(voxelScene, requiredHashDirBin, minSDF, maxSDF, minWeight, useRep);
#else
    int n = extractSurfacePointsWithRequiredBin(voxelScene, requiredHashDirBin, minSDF, maxSDF, minWeight, false);
#endif

    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender::extractSurfacePoints: Extracted " << n
                  << " surface points (SDF range: [" << minSDF << ", " << maxSDF
                  << "], minWeight: " << minWeight << ")" << std::endl;
    }

    return n;
}

int RayCastRender::extractSurfacePointsForDirection(const VoxelScene* voxelScene,
                                                    int directionBin,
                                                    float minSDF,
                                                    float maxSDF,
                                                    unsigned int minWeight) {
    if (!voxelScene) {
        std::cerr << "RayCastRender::extractSurfacePointsForDirection: Invalid voxelScene!" << std::endl;
        return 0;
    }

    int bin = -1;
#if VOXELSG_HASH_4D
    if (directionBin < 0 || directionBin > 5) {
        std::cerr << "RayCastRender::extractSurfacePointsForDirection: directionBin must be 0..5, got "
                  << directionBin << std::endl;
        return 0;
    }
    bin = directionBin;
#endif

    int n = extractSurfacePointsWithRequiredBin(voxelScene, bin, minSDF, maxSDF, minWeight, false);

    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender::extractSurfacePointsForDirection: dir=" << directionBin
                  << " -> " << n << " points" << std::endl;
    }

    return n;
}

int RayCastRender::extractSurfacePointsAllDirections(const VoxelScene* voxelScene,
                                                     int outCounts[6],
                                                     float minSDF,
                                                     float maxSDF,
                                                     unsigned int minWeight,
                                                     const std::string& savePathStem) {
    if (!outCounts) {
        return 0;
    }
    if (!voxelScene) {
        std::cerr << "RayCastRender::extractSurfacePointsAllDirections: Invalid voxelScene!" << std::endl;
        return 0;
    }

    int total = 0;
#if VOXELSG_HASH_4D
    for (int d = 0; d < 6; ++d) {
        outCounts[d] = extractSurfacePointsWithRequiredBin(voxelScene, d, minSDF, maxSDF, minWeight, false);
        total += outCounts[d];
        if (!savePathStem.empty() && outCounts[d] > 0) {
            std::string path = savePathStem + "_dir" + std::to_string(d) + ".ply";
            if (!saveExtractedSurfacePointsPLY(path)) {
                std::cerr << "RayCastRender::extractSurfacePointsAllDirections: failed to save " << path << std::endl;
            }
        }
    }
#else
    outCounts[0] = extractSurfacePointsWithRequiredBin(voxelScene, -1, minSDF, maxSDF, minWeight, false);
    for (int d = 1; d < 6; ++d) {
        outCounts[d] = 0;
    }
    total = outCounts[0];
    if (!savePathStem.empty() && total > 0) {
        std::string path = savePathStem + "_dir0.ply";
        if (!saveExtractedSurfacePointsPLY(path)) {
            std::cerr << "RayCastRender::extractSurfacePointsAllDirections: failed to save " << path << std::endl;
        }
    }
#endif

    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender::extractSurfacePointsAllDirections: total " << total << " points across dirs" << std::endl;
    }
    return total;
}

/**
 * Save extracted surface points as PLY
 */
bool RayCastRender::saveExtractedSurfacePointsPLY(const std::string& filePath) {
    if (!m_d_extractedPositions || m_numExtractedPoints == 0) {
        std::cerr << "RayCastRender::saveExtractedSurfacePointsPLY: No points to save!" << std::endl;
        return false;
    }
    
    // Download data from GPU
    std::vector<float4> h_positions(m_numExtractedPoints);
    std::vector<float4> h_colors(m_numExtractedPoints);
    std::vector<float4> h_normals(m_numExtractedPoints);
    
    cudaMemcpy(h_positions.data(), m_d_extractedPositions, 
               m_numExtractedPoints * sizeof(float4), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_colors.data(), m_d_extractedColors, 
               m_numExtractedPoints * sizeof(float4), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_normals.data(), m_d_extractedNormals, 
               m_numExtractedPoints * sizeof(float4), cudaMemcpyDeviceToHost);
    
    // Create output directory if needed
    fs::path outPath(filePath);
    fs::create_directories(outPath.parent_path());
    
    // Write PLY file
    std::ofstream ofs(outPath);
    if (!ofs.is_open()) {
        std::cerr << "RayCastRender::saveExtractedSurfacePointsPLY: Failed to open file: " << filePath << std::endl;
        return false;
    }
    
    // Filter valid points
    size_t validCount = 0;
    for (size_t i = 0; i < m_numExtractedPoints; i++) {
        const auto& pos = h_positions[i];
        if (std::isfinite(pos.x) && std::isfinite(pos.y) && std::isfinite(pos.z)) {
            validCount++;
        }
    }
    
    // Write PLY header
    ofs << "ply\n";
    ofs << "format ascii 1.0\n";
    ofs << "comment Generated by RayCastRender::extractSurfacePoints\n";
    ofs << "element vertex " << validCount << "\n";
    ofs << "property float x\nproperty float y\nproperty float z\n";
    ofs << "property float nx\nproperty float ny\nproperty float nz\n";
    ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    ofs << "end_header\n";
    
    // Write points
    auto toColorChannel = [](float v) -> int {
        if (!std::isfinite(v)) return 255;
        v = std::min(std::max(v, 0.0f), 1.0f);
        return static_cast<int>(v * 255.0f + 0.5f);
    };
    
    for (size_t i = 0; i < m_numExtractedPoints; i++) {
        const auto& pos = h_positions[i];
        if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z)) {
            continue;
        }
        
        const auto& col = h_colors[i];
        const auto& norm = h_normals[i];
        
        int r = toColorChannel(col.x);
        int g = toColorChannel(col.y);
        int b = toColorChannel(col.z);
        
        ofs << pos.x << " " << pos.y << " " << pos.z << " "
            << norm.x << " " << norm.y << " " << norm.z << " "
            << r << " " << g << " " << b << "\n";
    }
    
    if (GlobalParamsConfig::get().g_debugVerbose) {
        std::cout << "RayCastRender::saveExtractedSurfacePointsPLY: Saved " << validCount
                  << " points to " << filePath << std::endl;
    }
    return true;
}

