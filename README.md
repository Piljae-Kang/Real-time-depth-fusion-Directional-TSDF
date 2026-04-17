# VoxelSG

VoxelSG is a CUDA-based voxel hashing and TSDF reconstruction prototype for multi-frame 3D scanning data.
The current codebase focuses on taking frame-wise scan outputs, converting them into depth-map-like observations,
integrating them into a sparse voxel volume on the GPU, and producing reconstructed geometry through ray casting
and surface-point extraction.

This repository is not yet organized as a polished library or command-line tool. It is a research/development codebase:

- several paths are hard-coded,
- many runtime options are controlled by compile-time macros or local variables,
- the default workflow assumes a Windows + Visual Studio + CUDA environment,
- some folder names follow legacy experiment conventions and typos that are still used by the loader.

If you want a concise description of the project: VoxelSG loads scan frames, generates per-frame depth observations,
integrates them into a sparse TSDF hash volume, optionally streams blocks between GPU and CPU, and renders or exports
the reconstructed surface for debugging and analysis.

## What This Repository Implements

The main executable in `VoxelSG/src/voxelSG.cpp` currently performs the following steps:

1. Load scan data, camera intrinsics, point clouds, and transforms from a dataset folder.
2. Convert point clouds (`src_0`, `src_45`, or their merged version) into custom depth maps.
3. Initialize a sparse voxel scene backed by a GPU hash table.
4. Optionally stream voxel blocks between GPU and CPU to keep memory usage bounded.
5. Integrate each frame into the TSDF volume.
6. Ray-cast the reconstructed volume from the current camera pose.
7. Save rendered point clouds, extracted surface points, and multiple timing/debug logs.

The implementation is centered around sparse volumetric fusion rather than a full end-user scanning product.

## Core Ideas

### 1. Sparse voxel hashing

The scene is stored in a hash-based sparse voxel structure instead of a dense 3D grid.
This allows the code to allocate voxel blocks only where observations exist, which is essential for handling
larger scenes without exhausting GPU memory.

Main files:

- `VoxelSG/include/CUDAHashData.h`
- `VoxelSG/include/CUDAHashRef.h`
- `VoxelSG/src/CUDAHashRef.cu`

### 2. TSDF integration from depth-like observations

Observed geometry is fused into a Truncated Signed Distance Function (TSDF) volume. The main integration path accepts:

- per-pixel 3D points,
- per-pixel colors,
- per-pixel normals,
- camera intrinsics,
- camera-to-world transforms.

Main files:

- `VoxelSG/include/VoxelScene.h`
- `VoxelSG/src/VoxelScene.cpp`
- `VoxelSG/src/VoxelScene.cu`
- `VoxelSG/src/IntegrationKernel.cu`

### 3. Direction-aware hashing / directional fusion

The repository currently enables a directional hashing mode by default through `VOXELSG_HASH_4D=1`
in `VoxelSG/include/CUDAHashRef.h`. In this mode, hash entries are keyed not only by spatial block position
but also by a direction bin, which is useful when different viewing directions should be represented separately.

Related implementation includes:

- direction-tagged hash slots,
- directional surface extraction,
- optional directional blending passes after integration.

Main files:

- `VoxelSG/include/CUDAHashRef.h`
- `VoxelSG/include/RayCastRender.h`
- `VoxelSG/src/VoxelScene.cu`
- `VoxelSG/src/RayCastRender.cu`

### 4. GPU-CPU block streaming

For larger reconstructions, voxel blocks can be streamed out of GPU memory into a CPU-side chunk structure and later
streamed back in when needed. This is managed by `VoxelStreamingManager`.

The current implementation includes:

- GPU-side block discovery for stream-out,
- CPU-side chunk-grid storage,
- stream-in reinsertion into the hash table,
- timing logs and debug dumps for streaming behavior.

Main files:

- `VoxelSG/include/VoxelStreamingManager.h`
- `VoxelSG/src/VoxelStreamingManager.cpp`
- `VoxelSG/src/VoxelStreamingManager.cu`

### 5. Ray-cast rendering and surface extraction

After fusion, the code can render the current TSDF volume by ray casting and export point clouds or surface candidates.
In directional mode, it can also extract surface points for a camera-facing direction or for all direction bins.

Main files:

- `VoxelSG/include/RayCastRender.h`
- `VoxelSG/src/RayCastRender.cpp`
- `VoxelSG/src/RayCastRender.cu`

### 6. Depth map generation from scan point clouds

The current pipeline often does not integrate the original stored depth map directly. Instead, it reprojects scan point
clouds into a synthetic depth map representation using `CustomDepthMapGenerator`, and then integrates that into the TSDF volume.

Main files:

- `VoxelSG/include/CustomDepthMapGenerator.h`
- `VoxelSG/src/CustomDepthMapGenerator.cpp`

## Main Components

### Entry point

The main executable starts in:

- `VoxelSG/src/voxelSG.cpp`

This file currently contains the experiment script-like workflow for:

- selecting a dataset by name,
- setting the dataset root path,
- choosing whether to use custom or loaded depth maps,
- enabling/disabling streaming,
- integrating multiple frames,
- saving reconstruction outputs.

### Scan-data loaders

The repository contains two loader paths:

- `VoxelSG/include/scanData.h` and `VoxelSG/src/scanData.cpp`
- `VoxelSG/include/scanData2.h` and `VoxelSG/src/scanData2.cpp`

`ScanDataLoader` is the primary loader used in the current `HUBITZ_DATA_NEW` path inside `voxelSG.cpp`.
It loads:

- `base_params/`
- `img_params/`
- `matrix_params/`
- `depthmap_params/`
- `pointColud_params/`
- `camera_params/`

Note that `pointColud_params/` is spelled exactly this way in the current loader and should match the on-disk folder name.

### Voxel scene and integration

`VoxelScene` is the main reconstruction object. It owns the sparse hash volume, GPU memory, integration passes,
and per-run output directory management.

Important behavior:

- allocates GPU memory on construction,
- initializes an `output/<timestamp>/` directory,
- writes `global_parameters.txt`,
- logs heap/block statistics,
- can log per-frame integration timing.

### Streaming manager

`VoxelStreamingManager` manages block residency between GPU memory and CPU chunk storage. In the current main pipeline,
stream-out and stream-in are triggered per frame before TSDF integration.

### Visualization and debug utilities

The repository also includes helper code for:

- Open3D point-cloud visualization,
- custom depth-map visualization,
- PLY export,
- timing report generation,
- streaming debug dumps.

Main files:

- `VoxelSG/include/VoxelVisualizer.h`
- `VoxelSG/src/VoxelVisualizer.cpp`
- `VoxelSG/include/IntegrationTimingLog.h`
- `VoxelSG/src/IntegrationTimingLog.cpp`

## Pipeline Overview

The current default workflow in `VoxelSG/src/voxelSG.cpp` is:

1. Select a scan sequence by setting `data_name`.
2. Set `scanDataPath` to the local dataset root.
3. Load the scan sequence through `ScanDataLoader`.
4. Initialize `GlobalParamsConfig` and construct `VoxelScene`.
5. Generate custom depth maps from frame-wise point clouds using `CustomDepthMapGenerator`.
6. For each frame:
   - prepare GPU buffers for depth/color/normal maps,
   - optionally stream blocks out of GPU memory,
   - optionally stream required blocks back into GPU memory,
   - integrate the frame into the TSDF volume,
   - ray-cast the current volume,
   - save point-cloud and surface extraction outputs.

In the current code, `USE_CUSTOM_DEPTHMAP` is set to `true`, so the main path integrates generated depth maps
derived from point clouds rather than relying on the originally loaded depth maps.

## Expected Input Data Layout

The exact dataset layout depends on which loader you use, but the main `ScanDataLoader` path expects a scan folder like:

```text
<scanDataPath>/
|-- base_params/
|-- camera_params/
|-- depthmap_params/
|-- img_params/
|   |-- current_img_0/
|   |-- current_img_45/
|   |-- confidence_map_0/
|   |-- confidence_map_45/
|   |-- deeplearning_inference/
|   `-- depthmap_mask/
|-- matrix_params/
`-- pointColud_params/
    |-- src_0_mesh/
    `-- src_45_mesh/
```

Important notes:

- `pointColud_params` is not a typo in this README; it matches the current source code.
- Several loaders expect numbered files such as `000000.bin` or `000000.txt`.
- Camera transforms and frame counts are inferred from the dataset contents.
- The current code still assumes local research data conventions, so manual path adjustment is usually required.

## Build Requirements

The Visual Studio project currently references the following environment:

- Windows
- Visual Studio 2019 toolset (`v142`)
- CUDA 12.9
- OpenCV 4.5.0
- Open3D
- Eigen
- GLEW
- GLFW

The include and library paths in `VoxelSG/VoxelSG.vcxproj` are currently set to machine-specific locations such as:

- `C:\opencv45\build\include`
- `C:\open3d\include`
- `C:\Eigen\eigen3`
- `C:\glew-2.1.0\include`
- `C:\glfw-3.4.bin.WIN64\include`
- `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\include`

You will likely need to edit these paths before the solution builds on a different machine.

## How To Build

1. Open `VoxelSG.sln` in Visual Studio.
2. Verify that CUDA is installed and the CUDA build customization is available.
3. Update include/library paths in `VoxelSG/VoxelSG.vcxproj` if your local dependency locations differ.
4. Build `x64` `Release` or `Debug`.

## How To Run

The current project is controlled primarily by source edits rather than command-line arguments.

### 1. Choose the dataset

In `VoxelSG/src/voxelSG.cpp`, edit:

- `data_name`
- `scanDataPath`

The current default path is a local machine path and will not work elsewhere without modification.

### 2. Choose major runtime options

In `VoxelSG/src/voxelSG.cpp`, review:

- `#define ENABLE_RAY_CAST_RENDERING`
- `#define HUBITZ_DATA_NEW`
- `#define ENABLE_STREAMING 1`
- `const bool USE_CUSTOM_DEPTHMAP = true`

These control:

- whether the ray-cast renderer is used,
- which scan-data loader path is compiled,
- whether GPU-CPU streaming is active,
- whether the reconstruction integrates generated depth maps or loaded depth maps.

### 3. Adjust frame count and loader defaults

In `VoxelSG/src/scanData.cpp`, review:

- `frame_idx`
- image/depth resolution assumptions

The current constructor contains experiment-specific default frame counts such as `1500`, so you will usually want
to adapt this for a new dataset.

### 4. Adjust global reconstruction parameters

In `VoxelSG/src/globalParamasConfig.cpp`, review parameters such as:

- `g_SDFVoxelSize`
- `g_SDFTruncation`
- `g_hashNumSlots`
- `g_hashNumSDFBlocks`
- `g_streamingEnabled`
- `g_streamingVoxelExtents`
- `g_streamingGridDimensions`
- `g_streamingRadius`
- `g_debugVerbose`
- `g_perfLogIntegration`

These values strongly affect memory usage, reconstruction quality, and debug verbosity.

### 5. Run from Visual Studio

After building, run the `VoxelSG` executable from Visual Studio. The program currently behaves like an experiment driver:

- it loads the configured dataset,
- creates an output directory,
- processes the configured frame range,
- writes multiple visualization and debug artifacts to disk.

## Output Structure

Each run creates a timestamped directory under:

- `output/<timestamp>/`

Typical outputs include:

- `global_parameters.txt`
- `heap_block_log.txt`
- `integration_timing_log.txt`
- `stream_in_insert_log.txt`
- `direction_multiplicity_log.txt`
- `raycast_outputs/frame_<i>.ply`
- `extract_points_from_voxel/surface_points_frame_<i>.ply`
- `extract_points_from_voxel/surface_per_dir/frame_<i>_dir*.ply`
- custom depth-map previews written by visualization utilities
- streaming debug dumps under folders such as `streaming_debugging/`

The exact set of files depends on compile-time flags, runtime settings, and whether directional hashing is enabled.

## Repository Structure

```text
.
|-- README.md
|-- VoxelSG.sln
|-- VoxelSG/
|   |-- include/
|   |   |-- CUDAHashData.h
|   |   |-- CUDAHashRef.h
|   |   |-- CustomDepthMapGenerator.h
|   |   |-- RayCastRender.h
|   |   |-- VoxelScene.h
|   |   |-- VoxelStreamingManager.h
|   |   |-- VoxelVisualizer.h
|   |   |-- globalPramasConfig.h
|   |   |-- scanData.h
|   |   `-- scanData2.h
|   |-- src/
|   |   |-- CustomDepthMapGenerator.cpp
|   |   |-- IntegrationKernel.cu
|   |   |-- IntegrationTimingLog.cpp
|   |   |-- RayCastRender.cpp
|   |   |-- RayCastRender.cu
|   |   |-- VoxelScene.cpp
|   |   |-- VoxelScene.cu
|   |   |-- VoxelStreamingManager.cpp
|   |   |-- VoxelStreamingManager.cu
|   |   |-- VoxelVisualizer.cpp
|   |   |-- globalParamasConfig.cpp
|   |   |-- scanData.cpp
|   |   |-- scanData2.cpp
|   |   `-- voxelSG.cpp
|   `-- debugging/
|       |-- extract_points_from_voxel/
|       |-- rendering/
|       `-- streaming/
`-- output/                        # generated at runtime
```

## Important Notes and Limitations

- This repository is currently Windows-first and Visual-Studio-first.
- It is not yet packaged as a reusable SDK or CLI application.
- The main workflow depends on hard-coded paths and experiment-specific constants.
- Some folder names and output names are legacy names and should not be treated as polished API design.
- The codebase mixes production logic, debugging utilities, timing instrumentation, and experiment scripts.
- If you are adapting this project to a new dataset, plan on changing both source code and project settings.

## Suggested Documentation Link

If this repository is used alongside a paper, thesis, or internal technical note, it is a good idea to add the link here
instead of overloading the README with every algorithmic derivation:

- Paper / preprint: `[Add PDF link here]`
- Project page: `[Add project page link here]`

That keeps the README focused on code organization and reproducibility, while moving full implementation detail and theory
to the document that is better suited for it.

## Citation

If you use this repository in academic work, please cite the associated paper or technical report once bibliographic
information is available.

