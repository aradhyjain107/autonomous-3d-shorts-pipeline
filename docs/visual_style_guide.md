# Visual Style Guide — Zack-Calibrated High-Key PBR & Physical Simulation

*Last Updated: 2026-11-24 | Unified Dual-Platform Master Standard (Cycles GPU + UV PBR + Real Simulation)*

## 1. Core Visual Philosophy: Everyday Relatability + Physical Deformation

Every frame must pass the **Muted Titleless 0.5-Second Scroll Test** on both YouTube Shorts and Instagram Reels:
1. **Everyday Human Context First (Zero Unscripted Lab Plinths):** Anchor Beat 0–1 inside the object's **real human environment** (`build_everyday_tabletop_stage`, sunlit car footwell, street curb, airplane window with articulated human hand via `build_articulated_human_hand`). **Never** surround everyday consumer objects with repetitive 19th-century brass pressure gauges or dark grey museum pedestals unless a gauge is explicitly spoken in narration.
2. **High-Key Commercial Exposure (`AgX - Punchy` & Zack Cerulean/Petrol-Teal Palette):** Use `configure_render_cycles_gpu(..., exposure=0.18)` with `AgX - Punchy`, `setup_zack_daylight_sky_world` (cobalt-cerulean sky + packed 2K HDRI + crisp `SUN` lamp) for outdoor scenes, and `build_beat_environment_set(..., theme="dark_macro_cyclorama")` (curved petrol-teal `#09253A` -> `#1B6CA8` infinity cove + warm amber key) for studio cutaways — zero washed-out cement-grey boxes or muddy grey vignettes.
3. **Physical Multi-Layer PBR Shaders (`materials.py` & `uv_pbr.py`):** Use `make_automotive_car_paint` (metallic micro-flake + Fresnel flop + `Coat Weight=1.0`), `make_anisotropic_brushed_metal` (`chrome`, `aluminum`, `stainless`, `gunmetal`, `brass`, `copper`), `make_tinted_automotive_glass`, `make_vulcanized_tire_rubber`, `make_mineral_aggregate_stone` (`ObjectInfo.Random` multi-mineral variation), `make_uv_wood_pbr`, and `make_uv_printed_can_label_pbr` — zero giant low-frequency Perlin blotches or `0.38x` AO muddying.
4. **Sculpted Lofted Geometry & Real Physics (`geometry.py`, `sim_fx.py`):** Use `build_profile_lofted_mesh` for curved hoods/cabs/fuselages, `build_sculpted_rock_prototypes` for multi-mineral cobbles/fractured clasts, `add_cloth_pressure_deformation`, `add_rigid_body_shatter`, `add_advected_particle_stream`, and `add_dynamic_wave_ripples`.
5. **Single-World Continuous X-Ray Camera Glides:** Prefer staging connected physical worlds with `animate_continuous_xray_journey` + `make_xray_shell_material` / `make_glowing_cutaway_rim` (`0.95..1.65` emission aligned with compositor `0.92` Fog Glow threshold) so the camera glides seamlessly from exterior human action into interior cutaway mechanics.

---

## 2. Dual-Engine Blender 5.3 Rendering (`CYCLES` OptiX GPU Primary)

- **100% Google Colab GPU Rendering (`RENDER_SPEC["engine"] == "CYCLES"`, `DEFAULT_RENDER_BACKEND == "colab"`):** Both pre-render lookdev stills and full 900-frame episode masters route exclusively to Google Colab GPU (`L4 -> G4 -> A100 -> T4` OptiX/CUDA, `64` adaptive samples, `threshold = 0.02`, GPU `OPENIMAGEDENOISE`, zero local Mac rendering) via a non-blocking detached remote driver with content-addressed `.blend` caching and live proxy streaming—delivering real `Transmission Weight = 0.94+` glass/liquid refraction (`IOR = 1.49 / 1.333`), caustic meniscus, multi-bounce GI, and Random-Walk SSS human skin (`make_stylized_skin_material`).
- **True 1:1 Physical Scale:** Model props at real metric dimensions (e.g., `12.2 cm` soda can via `build_pbr_beverage_can`) and frame macro shots naturally (`macro` / `cutaway` camera names unlock `0.08m` near-lens clearance in `scene_validator.py`).

---

## 3. Curated CC0 Asset Library & Anti-Copy Rules

1. **Reusable Internet-Harvested 3D Library First (`assets_library/manifest.json` + `pipeline/asset_harvester.py`):**
   - Load SHA-256-verified studio PBR `.blend`/`.glb` props, NIH Human Reference Atlas medical organs (`anat_human_heart_male`, `anat_human_brain_male`, `anat_human_lungs_male`, `anat_human_eye`, `anat_human_body_skin_male`), Khronos/Poly Haven tools & vehicles, NASA aerospace, and Smithsonian scans via `load_curated_cc0_asset(asset_id, target_max_dim=...)`.
   - Light scenes with packed 2K Poly Haven `.hdr` IBL (`setup_hdri_world("hdri_studio_small_09")` / `"hdri_daylight_puresky"`) and scanned 1K ambientCG PBR surfaces (`load_scanned_pbr_material`).
   - Whenever an episode introduces a new real-world object, run `.venv/bin/python -m pipeline.asset_harvester search --query "<object>"` (`include_stylized=False`, zero Kenney game-jam blocks) and `fetch` (or `run_daily.py --fetch-refs`) before writing custom `bmesh` code. Favor rich sculpted multi-part geometry (`build_profile_lofted_mesh`, `build_sculpted_rock_prototypes`, `ShaderNodeBevel`) over bare `_part_box` cubes.
2. **Strict Anti-Theft Guardrails:**
   - Never import unvetted meshes outside `assets_library/`.
   - Never project or load scraped `build/references/` or `build/benchmarks/` photos onto geometry.
   - Strip all real-world corporate logos, trademarks, and channel watermarks (`ZACK D FILMS`).
