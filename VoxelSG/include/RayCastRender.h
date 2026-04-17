#pragma once

#include "CUDAHashData.h"
#include "CUDAHashRef.h"
#include <cuda_runtime.h>
#include <string>

// Forward declaration
class VoxelScene;

/**
 * RayCastRender: Ray casting renderer for voxel-based SDF
 *
 * Key Features:
 * - Ray casting through SDF voxel grid
 * - Zero-crossing detection using bisection
 * - Trilinear interpolation for smooth SDF sampling
 * - Output depth, color, and normal maps
 */
class RayCastRender {
private:
    bool m_isAllocated;
    int m_width;
    int m_height;
    
    // GPU output buffers
    float4* m_d_outputDepth;
    float4* m_d_outputColor;
    float4* m_d_outputNormal;
    float4* m_d_outputPosition;
    
    // Extracted surface points buffers
    float4* m_d_extractedPositions;  // xyz + padding
    float4* m_d_extractedColors;     // rgb + padding
    float4* m_d_extractedNormals;    // normal xyz + padding
    int* m_d_extractedCount;         // Atomic counter for extracted points
    int m_maxExtractedPoints;        // Maximum number of points to extract
    int m_numExtractedPoints;         // Actual number of extracted points

    /** requiredHashDirBin: -1 = all dirs (4D: per-slot slot.dir), 0..5 = that bin only.
     *  useSpatialRepDir(4D만): requiredHashDirBin==-1일 때 공간 블록당 weight 합 최대 dir만 추출. */
    int extractSurfacePointsWithRequiredBin(const VoxelScene* voxelScene,
                                            int requiredHashDirBin,
                                            float minSDF,
                                            float maxSDF,
                                            unsigned int minWeight,
                                            bool useSpatialRepDir = false);
    
public:
    /**
     * Constructor
     */
    RayCastRender();
    
    /**
     * Destructor
     */
    ~RayCastRender();
    
    /**
     * Initialize renderer with output size
     * @param width output image width
     * @param height output image height
     */
    bool initialize(int width, int height);
    
    /**
     * Render SDF using ray casting
     * @param voxelScene pointer to VoxelScene containing SDF data
     * @param cameraPos camera position in world space
     * @param cameraTransform camera transformation matrix (4x4)
     * @param fx, fy, cx, cy camera intrinsics
     * @param minDepth, maxDepth depth range
     */
    void render(const VoxelScene* voxelScene,
                float3 cameraPos,
                float* cameraTransform,
                float fx, float fy, float cx, float cy,
                float minDepth, float maxDepth);
    
    /**
     * Download rendered results from GPU
     * @param h_outputDepth host buffer for depth
     * @param h_outputColor host buffer for color
     * @param h_outputNormal host buffer for normals
     */
    void downloadResults(float4* h_outputDepth,
                        float4* h_outputColor,
                        float4* h_outputNormal);

    // Download only depth (1-channel float) for direct imshow
    void downloadDepthFloat(float* h_outputDepthFloat);

    /**
     * Save current raycast point cloud (world positions + colors) as PLY
     */
    bool savePointCloudPLY(const std::string& filePath);
    
    /**
     * Extract surface points (voxelwise). Hash 슬롯을 순회하며 표면 후보를 모읍니다.
     * @param cameraPose4x4RowMajor VOXELSG_HASH_4D 이고 non-null이면, 카메라 +Z 반대 방향 bin만
     *        추출(레이캐스트와 동일). nullptr이면 공간 블록당 voxel weight 합이 가장 큰 dir 하나만 추출(중복 면 완화).
     */
    int extractSurfacePoints(const VoxelScene* voxelScene,
                             float minSDF = -0.01f,
                             float maxSDF = 0.01f,
                             unsigned int minWeight = 1,
                             const float* cameraPose4x4RowMajor = nullptr);

    /**
     * 단일 방향 bin(0..5: +X,-X,+Y,-Y,+Z,-Z)에 해당하는 슬롯만 추출.
     * VOXELSG_HASH_4D가 꺼져 있으면 directionBin은 무시되고 전체 해시와 동일하게 한 번만 의미가 있습니다.
     */
    int extractSurfacePointsForDirection(const VoxelScene* voxelScene,
                                         int directionBin,
                                         float minSDF = -0.01f,
                                         float maxSDF = 0.01f,
                                         unsigned int minWeight = 1);

    /**
     * 6방향 각각 추출. outCounts[0..5]에 방향별 점 개수, 반환값은 합계.
     * savePathStem이 비어 있지 않으면 "{stem}_dir0.ply" .. "{stem}_dir5.ply" 로 저장.
     * (3D 모드에서는 dir0만 채우고 나머지는 0, PLY는 하나만 씁니다.)
     */
    int extractSurfacePointsAllDirections(const VoxelScene* voxelScene,
                                          int outCounts[6],
                                          float minSDF = -0.01f,
                                          float maxSDF = 0.01f,
                                          unsigned int minWeight = 1,
                                          const std::string& savePathStem = std::string());
    
    /**
     * Save extracted surface points as PLY
     * @param filePath output PLY file path
     * @return success status
     */
    bool saveExtractedSurfacePointsPLY(const std::string& filePath);
    
    /**
     * Get GPU buffer pointers (for direct GPU access)
     */
    float4* getOutputDepth() const { return m_d_outputDepth; }
    float4* getOutputColor() const { return m_d_outputColor; }
    float4* getOutputNormal() const { return m_d_outputNormal; }
    float4* getOutputPositions() const { return m_d_outputPosition; }
    
    int getWidth() const { return m_width; }
    int getHeight() const { return m_height; }
    
    bool isAllocated() const { return m_isAllocated; }
};

