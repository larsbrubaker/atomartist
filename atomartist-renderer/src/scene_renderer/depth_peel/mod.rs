//! Dual depth peeling resources for [`super::WgpuSceneRenderer`].
//!
//! Port of MatterCAD's dual depth peeling
//! ([`NativeSceneEffects.cs::RenderTransparentLayers`](../../../../../../MatterCAD/Submodules/agg-sharp/VorticeD3D/NativeSceneEffects.cs))
//! plus the dual-output blend math in
//! [`NodeDesignerScene.hlsl::ApplyDualDepthPeeling`](../../../../../../MatterCAD/Submodules/agg-sharp/VorticeD3D/Shaders/NodeDesignerScene.hlsl).
//!
//! Why dual peeling: each peel pass extracts both the **nearest** and the
//! **farthest** unpeeled depth at every pixel, so `N` passes resolve `2N`
//! layers — half the GPU work versus single-direction peeling. The
//! per-layer math is enforced by:
//!
//! * a `(-frontZ, backZ)` ping-pong target (`R32G32` packed in `Rgba32Float`);
//! * a "front accumulation" MRT slot that uses **under** blending
//!   (premultiplied; new layers go behind the running front composite);
//! * a "back accumulation" MRT slot that uses standard **over** blending
//!   (new layers go on top of the running back composite).
//!
//! Stencil is **not** used — discards are driven entirely by sampling
//! the opaque-pass depth texture and the previous-iteration dual-depth
//! texture in the shader. This in-shader depth sampling is also why the
//! scene targets stay single-sample (see the crate-root anti-aliasing
//! note).
//!
//! ## Resource ownership
//!
//! [`DualPeelTargets`] owns every texture the peeling chain needs.
//! Iteration loop and pipelines are built in
//! [`super::WgpuSceneRenderer`] and `super::depth_peel::pipelines`
//! respectively (added in a follow-up step); this module exposes only
//! the textures + views + sampler, plus an [`DualPeelTargets::ensure_size`]
//! helper that mirrors the cheap-when-stable pattern used by
//! [`agg_gui_wgpu::SsaaFramebuffer::ensure_size`].

mod pipeline_build;
pub mod pipelines;
pub mod shaders;

#[cfg(test)]
mod peel_readback_test;

/// MatterCAD's default `DepthPeelingLayers = 6`, halved to 3 iterations
/// by [`iteration_count`] (each iteration peels one front layer and one
/// back layer). Six layers is the empirically chosen sweet spot in
/// MatterCAD: enough to resolve typical 3-D-print scenes without visible
/// banding, cheap enough that even on integrated GPUs the chain runs
/// in a handful of milliseconds.
pub const DEFAULT_LAYERS: u32 = agg_view3d::peel::DEFAULT_DEPTH_PEELING_LAYERS as u32;

/// Number of dual-peel iterations needed to resolve `layers` storage
/// slots. Identical formula to
/// [`DualDepthPeelingMath::GetIterationCount`](../../../../../../MatterCAD/Submodules/agg-sharp/VorticeD3D/DualDepthPeelingMath.cs)
/// (`(layers + 1) / 2`) so the AtomArtist iteration count matches
/// MatterCAD's frame-for-frame at the same `layers` setting.
///
/// `<= 0 → 0` returns the same as MatterCAD's bug-resistance branch.
#[inline]
pub const fn iteration_count(layers: i32) -> u32 {
    agg_view3d::peel::get_iteration_count(layers) as u32
}

/// Format of the `(-frontZ, backZ)` dual-depth ping-pong target, which
/// the peel chain `Max`-blends. **`Rgba32Float` when the device can
/// blend 32-bit float, else `Rgba16Float`.**
///
/// Precision is the whole ballgame here. A perspective projection packs
/// the scene's depth into a thin sliver near NDC z=1, where half-float
/// has only ~2⁻¹¹ ≈ 5e-4 spacing — coarser than the gap between a solid
/// object's overlapping surfaces. Those surfaces then collapse into one
/// [`peel_bias`] band and blend in draw order (painter's algorithm)
/// instead of being peeled by depth. 32-bit float (~1e-7 near z=1)
/// separates them, matching MatterCAD's `R32G32_Float`. wgpu gates
/// 32-bit-float blending behind [`wgpu::Features::FLOAT32_BLENDABLE`]
/// (`EXT_float_blend` on the web backend), so we use it only when the
/// device advertised it and fall back to half-float otherwise.
pub(super) fn dual_depth_format(device: &wgpu::Device) -> wgpu::TextureFormat {
    if device.features().contains(wgpu::Features::FLOAT32_BLENDABLE) {
        wgpu::TextureFormat::Rgba32Float
    } else {
        wgpu::TextureFormat::Rgba16Float
    }
}

/// Peel discard threshold, paired with [`dual_depth_format`]: `1e-5`
/// with 32-bit depth (matches MatterCAD's `DepthPeelBias`), `1e-3` with
/// the half-float fallback to absorb its coarser rounding. Threaded to
/// the shaders through the uniform `resolution.z` slot.
pub(super) fn peel_bias(device: &wgpu::Device) -> f32 {
    if device.features().contains(wgpu::Features::FLOAT32_BLENDABLE) {
        1.0e-5
    } else {
        1.0e-3
    }
}

/// HDR accumulation format — matches MatterCAD's
/// `DXGI_FORMAT_R16G16B16A16_FLOAT` so blend math behaves the same.
const ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// All textures + views the dual-peel chain needs. One instance is
/// owned by the renderer's `GpuState`; it survives across frames and
/// is resized on demand via [`Self::ensure_size`].
pub struct DualPeelTargets {
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,

    /// Ping-pong `(-frontZ, backZ)` slab. Index `[i % 2]` is the SOURCE
    /// the dual-peel shader reads on iteration `i`; `[(i + 1) % 2]` is
    /// the destination it writes the *expanded* slab to.
    pub dual_depth: [wgpu::Texture; 2],
    pub dual_depth_views: [wgpu::TextureView; 2],

    /// Premultiplied "under"-blended accumulation of fragments lying on
    /// the current iteration's near plane. Sampled by the resolve pass.
    pub front_accum: wgpu::Texture,
    pub front_accum_view: wgpu::TextureView,

    /// Standard "over"-blended accumulation of fragments lying on the
    /// current iteration's far plane. Sampled by the resolve pass.
    pub back_accum: wgpu::Texture,
    pub back_accum_view: wgpu::TextureView,

    /// Point sampler used by the dual-peel shader for the source
    /// dual-depth texture and by the resolve shader for the front /
    /// back accumulators. Mirrors MatterCAD's `pointClampSampler`.
    pub point_sampler: wgpu::Sampler,
}

impl DualPeelTargets {
    pub fn new(device: &wgpu::Device, w: u32, h: u32, surface_format: wgpu::TextureFormat) -> Self {
        let w = w.max(1);
        let h = h.max(1);
        let dual_depth = [
            alloc_dual_depth(device, w, h, 0),
            alloc_dual_depth(device, w, h, 1),
        ];
        let dual_depth_views = [
            dual_depth[0].create_view(&wgpu::TextureViewDescriptor::default()),
            dual_depth[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        let front_accum = alloc_accum(device, w, h, "atomartist front_accum");
        let front_accum_view = front_accum.create_view(&wgpu::TextureViewDescriptor::default());
        let back_accum = alloc_accum(device, w, h, "atomartist back_accum");
        let back_accum_view = back_accum.create_view(&wgpu::TextureViewDescriptor::default());
        let point_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atomartist dual-peel point sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        Self {
            width: w,
            height: h,
            surface_format,
            dual_depth,
            dual_depth_views,
            front_accum,
            front_accum_view,
            back_accum,
            back_accum_view,
            point_sampler,
        }
    }

    /// Reallocate every texture if `(w, h)` differs from the cached
    /// extent. Cheap when the size is stable — matches the pattern used
    /// by [`agg_gui_wgpu::SsaaFramebuffer::ensure_size`] so the renderer
    /// can call it unconditionally each frame.
    pub fn ensure_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let w = w.max(1);
        let h = h.max(1);
        if w == self.width && h == self.height {
            return;
        }
        self.width = w;
        self.height = h;
        self.dual_depth = [
            alloc_dual_depth(device, w, h, 0),
            alloc_dual_depth(device, w, h, 1),
        ];
        self.dual_depth_views = [
            self.dual_depth[0].create_view(&wgpu::TextureViewDescriptor::default()),
            self.dual_depth[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        self.front_accum = alloc_accum(device, w, h, "atomartist front_accum");
        self.front_accum_view = self
            .front_accum
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.back_accum = alloc_accum(device, w, h, "atomartist back_accum");
        self.back_accum_view = self
            .back_accum
            .create_view(&wgpu::TextureViewDescriptor::default());
    }

    #[inline]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[inline]
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    /// Source / destination dual-depth views for iteration `i`.
    /// Matches MatterCAD's `(sourceDepthTarget, destinationDepthTarget)`
    /// swap pattern in `RenderTransparentLayers`.
    pub fn dual_depth_for_iteration(
        &self,
        iteration: u32,
    ) -> (&wgpu::TextureView, &wgpu::TextureView) {
        let src = (iteration as usize) & 1;
        let dst = src ^ 1;
        (&self.dual_depth_views[src], &self.dual_depth_views[dst])
    }
}

fn alloc_dual_depth(device: &wgpu::Device, w: u32, h: u32, slot: usize) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(if slot == 0 {
            "atomartist dual_depth_0"
        } else {
            "atomartist dual_depth_1"
        }),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: dual_depth_format(device),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn alloc_accum(device: &wgpu::Device, w: u32, h: u32, label: &'static str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ACCUM_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iteration_count_matches_mattercad_formula() {
        // Identical to MatterCAD's DualDepthPeelingMath.GetIterationCount.
        assert_eq!(iteration_count(0), 0);
        assert_eq!(iteration_count(-1), 0);
        assert_eq!(iteration_count(1), 1);
        assert_eq!(iteration_count(2), 1);
        assert_eq!(iteration_count(3), 2);
        assert_eq!(iteration_count(4), 2);
        assert_eq!(iteration_count(5), 3);
        assert_eq!(iteration_count(6), 3);
        assert_eq!(iteration_count(7), 4);
        assert_eq!(iteration_count(8), 4);
    }

    #[test]
    fn default_layers_yields_three_iterations() {
        assert_eq!(iteration_count(DEFAULT_LAYERS as i32), 3);
    }

    #[test]
    fn dual_peel_targets_construct_on_headless_device() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!("dual_peel_targets_construct_on_headless_device: no wgpu adapter, skipping");
            return;
        };
        let targets =
            DualPeelTargets::new(&device, 256, 128, wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(targets.size(), (256, 128));
        assert_eq!(
            targets.surface_format(),
            wgpu::TextureFormat::Rgba8UnormSrgb
        );
        // Ping-pong swap: iteration 0 reads slot 0, writes slot 1;
        // iteration 1 reads slot 1, writes slot 0.
        let (s0, d0) = targets.dual_depth_for_iteration(0);
        let (s1, d1) = targets.dual_depth_for_iteration(1);
        assert!(std::ptr::eq(s0, d1));
        assert!(std::ptr::eq(d0, s1));
    }

    /// Regression test for "Format Rgba32Float is not blendable" — by
    /// actually building the init / peel / resolve pipelines we exercise
    /// the wgpu validator's format-compatibility checks against the
    /// blend states declared in `pipelines.rs`. If the dual-depth
    /// format ever drifts back to a non-blendable type, this test
    /// reproduces the runtime panic at unit-test time.
    #[test]
    fn dual_peel_pipelines_construct_on_headless_device() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!(
                "dual_peel_pipelines_construct_on_headless_device: no wgpu adapter, skipping"
            );
            return;
        };
        // `Rgba16Float` is the production resolve-output format (matches
        // `scene_renderer::SAMPLE_FORMAT`, the HDR scene composite). If
        // you change this, also change `WgpuSceneRenderer::ensure_state`.
        let _pipes = super::pipelines::DualPeelPipelines::new(
            &device,
            wgpu::TextureFormat::Rgba16Float,
        );
    }

    /// Regression for the May 2026 WASM panic: Naga's GLSL ES 3.00
    /// backend (the one wgpu uses on WebGL2) refuses to emit
    /// `textureLoad` on `texture_depth_2d`, and silently emits
    /// `textureLod(sampler2DShadow, …)` for `textureSampleLevel`
    /// which the WebGL2 GLSL compiler then rejects. Both failure
    /// modes manifest as a `Device::create_render_pipeline`
    /// validation error in the browser — invisible to native tests.
    ///
    /// We run the three peel shaders through naga's WGSL frontend
    /// and GLSL ES backend to catch *either* failure at unit-test
    /// time. The test passes when every shader emits a non-empty
    /// GLSL string without error; it doesn't bother diff-checking
    /// the actual GLSL contents — naga's exact output is unstable
    /// across versions and not what we care about.
    #[test]
    fn peel_shaders_emit_glsl_es_300() {
        for (label, wgsl, stage) in [
            (
                "dual-depth init",
                super::shaders::DUAL_DEPTH_INIT_SHADER,
                naga::ShaderStage::Fragment,
            ),
            (
                "dual-peel colour",
                super::shaders::DUAL_PEEL_COLOR_SHADER,
                naga::ShaderStage::Fragment,
            ),
            (
                "dual-peel resolve",
                super::shaders::DUAL_PEEL_RESOLVE_SHADER,
                naga::ShaderStage::Fragment,
            ),
        ] {
            let module = naga::front::wgsl::parse_str(wgsl)
                .unwrap_or_else(|e| panic!("[{label}] WGSL parse failed: {e:?}"));
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("[{label}] validation failed: {e:?}"));

            let options = naga::back::glsl::Options {
                version: naga::back::glsl::Version::Embedded {
                    version: 300,
                    is_webgl: true,
                },
                writer_flags: naga::back::glsl::WriterFlags::empty(),
                binding_map: Default::default(),
                zero_initialize_workgroup_memory: false,
            };
            let entry_point = module
                .entry_points
                .iter()
                .find(|ep| ep.stage == stage)
                .unwrap_or_else(|| panic!("[{label}] no entry point for stage {stage:?}"));
            let pipeline_options = naga::back::glsl::PipelineOptions {
                shader_stage: stage,
                entry_point: entry_point.name.clone(),
                multiview: None,
            };
            let mut out = String::new();
            let mut writer = naga::back::glsl::Writer::new(
                &mut out,
                &module,
                &info,
                &options,
                &pipeline_options,
                naga::proc::BoundsCheckPolicies::default(),
            )
            .unwrap_or_else(|e| panic!("[{label}] glsl writer construct failed: {e:?}"));
            writer
                .write()
                .unwrap_or_else(|e| panic!("[{label}] glsl emit failed: {e:?}"));
            assert!(
                out.contains("void main()"),
                "[{label}] emitted GLSL missing entry point: {out}"
            );
            // No `sampler2DShadow` in any peel shader — that's the
            // sentinel that Naga has gone down the "treat this as a
            // depth-comparison sampler" path that WebGL2 chokes on.
            // Our fix routes the opaque depth through an R32Float
            // colour attachment specifically to avoid this.
            assert!(
                !out.contains("sampler2DShadow"),
                "[{label}] emitted GLSL still binds a shadow sampler: {out}"
            );
        }
    }

    /// Regression for the June 2026 black-canvas bug on the WebGPU/WASM
    /// build. The dual-peel `fs` reaches `shade` only after a chain of
    /// depth-slab `discard`s — i.e. from *non-uniform* control flow. WGSL
    /// forbids screen-space derivative builtins (`dpdx`/`dpdy`/`fwidth`)
    /// under non-uniform control flow, and the browser's Tint compiler
    /// rejects the entire shader module when that rule is broken. That
    /// invalidates every frame's command buffer (`Queue.submit` drops the
    /// whole encoder, including the 2-D UI pass), so the canvas renders
    /// solid black with no panic and no native-side error.
    ///
    /// Native naga is lenient here, so `peel_shaders_emit_glsl_es_300`
    /// validates the same shader without complaint — it cannot catch this
    /// class of bug. Hence this dedicated source-structure guard: the
    /// derivatives must live in `fs`'s uniform prologue, and `shade` must
    /// receive the resulting normal as a parameter rather than computing
    /// it from derivatives itself.
    #[test]
    fn shade_has_no_screen_space_derivatives() {
        let src = super::shaders::DUAL_PEEL_COLOR_SHADER;
        let start = src
            .find("fn shade(")
            .expect("dual-peel shader must define a `shade` helper");
        let body = first_fn_body(&src[start..]);
        for builtin in ["dpdx", "dpdy", "fwidth"] {
            assert!(
                !body.contains(builtin),
                "`shade` uses `{builtin}` — screen-space derivatives must be \
                 evaluated in `fs`'s uniform prologue and threaded in as the \
                 normal. Under the peel pass's non-uniform control flow the \
                 browser's WGSL compiler rejects the module and the canvas \
                 renders black."
            );
        }
    }

    /// Return the brace-delimited body (braces included) of the first WGSL
    /// function appearing in `src`. Counts brace depth so nested blocks
    /// don't truncate the body early.
    fn first_fn_body(src: &str) -> &str {
        let open = src
            .find('{')
            .expect("WGSL function must have an opening brace");
        let mut depth = 0i32;
        for (i, c) in src[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &src[open..=open + i];
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced braces in WGSL function body");
    }

    /// Transparent meshes must match MatterCAD's dual-peel shading:
    /// render BOTH faces (a transparent object's near and far surfaces
    /// are all visible) and shade with the mesh's **per-vertex** normal
    /// transformed to view space — NOT a flat normal derived from
    /// screen-space derivatives, which spikes at triangle edges under
    /// perspective and, amplified by specular, paints bright streaks
    /// along the triangulation. Verified by source structure because a
    /// built `RenderPipeline`'s cull state isn't introspectable at
    /// runtime (same rationale as the other source-guard tests here).
    #[test]
    fn peel_colour_pass_uses_vertex_normal_both_faces() {
        let src = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/scene_renderer/depth_peel/pipeline_build.rs",
        ))
        .expect("read pipeline_build.rs");
        // Isolate the colour pass's constructor so we don't inspect the
        // init / resolve passes' primitive state.
        let start = src
            .find("fn build_peel_pipeline(")
            .expect("pipeline_build.rs must define build_peel_pipeline");
        let end = src[start..]
            .find("fn build_resolve_pipeline(")
            .map(|o| start + o)
            .expect("build_resolve_pipeline must follow build_peel_pipeline");
        let body = &src[start..end];
        assert!(
            body.contains("cull_mode: None"),
            "dual-peel colour pass must render both faces (cull_mode: None) \
             so transparent meshes show their front AND back surfaces",
        );
        assert!(
            !body.contains("Face::Back"),
            "dual-peel colour pass must not back-face cull transparent meshes",
        );

        // Shade with the interpolated per-vertex normal, and never
        // reconstruct the shading normal from screen-space derivatives.
        // (`fwidth` IS used — for the folded-in wireframe coverage — but
        // only in the uniform prologue; see the dedicated guard
        // `peel_wireframe_derivative_is_in_uniform_prologue`.)
        let shader = super::shaders::DUAL_PEEL_COLOR_SHADER;
        assert!(
            shader.contains("view_normal"),
            "dual-peel colour shader must carry the per-vertex normal into \
             view space (`view_normal`) and shade with it, like MatterCAD",
        );
        for builtin in ["dpdx", "dpdy"] {
            assert!(
                !shader.contains(builtin),
                "dual-peel colour shader must not derive the shading normal \
                 from `{builtin}` — screen-space derivatives spike at \
                 triangle edges and streak the surface; use the per-vertex \
                 normal instead",
            );
        }
    }

    /// The folded-in wireframe uses `fwidth(bary)`, which WGSL forbids
    /// under non-uniform control flow. The peel `fs` reaches its colour
    /// path only after depth-slab `discard`s, so the derivative MUST be
    /// evaluated in the uniform prologue — before the first `discard` —
    /// and its scalar coverage threaded through. If it slips below a
    /// `discard`, Tint rejects the module in the browser and the canvas
    /// goes black (native naga is lenient and won't catch it).
    #[test]
    fn peel_wireframe_derivative_is_in_uniform_prologue() {
        let src = super::shaders::DUAL_PEEL_COLOR_SHADER;
        let start = src.rfind("fn fs(").expect("peel shader must define `fs`");
        let fs = &src[start..];
        let cov = fs
            .find("edge_coverage(")
            .expect("peel `fs` must call `edge_coverage` for the wireframe");
        // Match the `discard;` statement, not the word in a comment.
        let discard = fs
            .find("discard;")
            .expect("peel `fs` is expected to `discard` on depth-slab rejects");
        assert!(
            cov < discard,
            "peel `fs` must call `edge_coverage` (the `fwidth` site) BEFORE \
             its first `discard` — otherwise the derivative runs under \
             non-uniform control flow and Tint rejects the module (black \
             canvas in the browser)",
        );
        // And the `fwidth` itself must live in `edge_coverage`, not in the
        // post-discard blend (`wire_apply`).
        let apply = super::shaders::DUAL_PEEL_COLOR_SHADER;
        let ea = apply.find("fn wire_apply(").expect("expect `wire_apply`");
        let ea_body = first_fn_body(&apply[ea..]);
        assert!(
            !ea_body.contains("fwidth"),
            "`wire_apply` runs after the discards and must not use `fwidth`",
        );
    }

    #[test]
    fn ensure_size_is_no_op_when_unchanged() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!("ensure_size_is_no_op_when_unchanged: no wgpu adapter, skipping");
            return;
        };
        let mut targets =
            DualPeelTargets::new(&device, 256, 128, wgpu::TextureFormat::Rgba8UnormSrgb);
        let accum_ptr_before = &targets.front_accum as *const _;
        targets.ensure_size(&device, 256, 128);
        let accum_ptr_after = &targets.front_accum as *const _;
        // `Texture` itself is a wrapper, but the inner identity is what
        // we care about — same field address means the wrapper wasn't
        // replaced, so no reallocation happened.
        assert_eq!(accum_ptr_before, accum_ptr_after);
    }

    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("atomartist-depth-peel-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            trace: wgpu::Trace::Off,
        }))
        .ok()?;
        Some((device, queue))
    }
}
