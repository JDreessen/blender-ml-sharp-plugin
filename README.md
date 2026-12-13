# ML-Sharp Blender plugin

This addon connects Blender to the bundled [ML-Sharp fork](./ml-sharp). It accepts a video or a directory of images, extracts video frames with `ffmpeg`, runs the existing `sharp predict` command, and imports each generated Gaussian-splat PLY through Blender's native PLY importer as a native point-cloud object.

Large splat files are imported one frame at a time. Blender handles the Gaussian point-cloud attributes and viewport rendering; the addon does not create replacement mesh geometry or instance a mesh per Gaussian.

## Install

The addon requires Blender 4.3 or newer so Blender's native Gaussian-splat PLY importer and point-cloud attributes are available.

1. Create the ML-Sharp environment from the repository root:

   ```bash
   python setup_ml_sharp.py
   ```

   This creates `.venv` with `--system-site-packages` and installs the fork in editable mode with its runtime dependencies. Existing system-installed PyTorch, torchvision, timm, and gsplat packages are therefore visible to ML-Sharp and do not need to be duplicated when their versions satisfy the requirements. An existing venv without system-site-packages is rejected rather than silently reused; remove it and rerun the script if necessary.
2. Confirm that `ffmpeg` is available to the Blender process. Optional venv, `sharp`, and `ffmpeg` overrides are stored under **Edit > Preferences > Add-ons > ML-Sharp Gaussian Splats**. Leave them blank to use the setup script's per-user venv configuration, automatic venv discovery, and `PATH`.
3. In Blender, choose **Edit > Preferences > Add-ons > Install...**, select the repository's `blender_ml_sharp` directory (or zip it first), enable **ML-Sharp Gaussian Splats**, and open **View3D > Sidebar > ML-Sharp**.

The first inference without a checkpoint downloads the model through ML-Sharp. The model's license in [`ml-sharp/LICENSE_MODEL`](./ml-sharp/LICENSE_MODEL) restricts it to research purposes; review that license before using the addon for a commercial 3D-printing workflow.

## Workflow

1. Use the file button to select a video or single image, or the folder button to select an image sequence. The output defaults to a sibling directory named `<input>_ml_sharp`; enable **Auto** to keep that behavior when changing inputs.
2. Choose extraction FPS, device, and optional checkpoint, then click **Generate Gaussian Splats**. The panel shows the current phase, percentage, file count, and latest ML-Sharp log line; updates are pushed to Blender's timer so it refreshes without extra interaction.
3. The addon creates `frames/` and `splats/` under the output directory and imports one native point-cloud object per PLY into the `ML-Sharp Splats` collection.
4. Select splat objects and make the desired reference active. **Align Selected to Active (Centroid)** applies a translation based on object centroids. **Merge Selected Splats** combines selected objects in world space while preserving Gaussian attributes.

Blender's native importer stores Gaussian attributes such as `position`, `radiance:base`, `scale`, and `rotation` on the point cloud. The imported point cloud is not a mesh reconstruction or watertight printable surface by itself.

## Motion and 3D-printing limitations

ML-Sharp predicts each frame independently from a monocular image. The alignment tool currently performs centroid translation only; it does not solve camera pose, non-rigid dog motion, or full ICP. For a printable dog model, use a controlled capture, keep the subject still where possible, and add a later registration/meshing stage (for example, rigid registration followed by outlier removal, surface reconstruction, and manifold repair).

The addon does not bundle ML-Sharp, its checkpoint, `torch`, `gsplat`, or `ffmpeg`; those remain separate dependencies and licenses.
