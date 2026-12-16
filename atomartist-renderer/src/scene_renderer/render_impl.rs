//! [`super::WgpuSceneRenderer`]'s `WgpuCustomRender::render` implementation.
//!
//! Lives in its own file so `scene_renderer/mod.rs` stays under the
//! 800-line guardrail — the render flow itself is ~460 lines of
//! per-pass orchestration and shrinking it without losing clarity
//! would require structural changes we'd rather make alongside a
//! real perf pass, not as part of the line-count fix.

use bytemuck::cast_slice;
use agg_gui_wgpu::{WgpuCustomRender, WgpuCustomRenderCtx};
use glam::Mat4;

use super::depth_peel::pipelines::{BodyDrawHandle, PeelUniforms};
use super::depth_peel::{iteration_count, DEFAULT_LAYERS};
use super::opaque_pass::Uniforms;
use super::post_outline::{self, OutlineUniforms};
use super::timings::{elapsed_ms, log_scene_timings, SceneTimings};
use super::util::normalize3;
use super::WgpuSceneRenderer;

/// Wireframe half-line width in **screen** pixels, before the
/// supersample multiplier. The edge shader works in framebuffer pixels,
/// so the value handed to it is this scaled by the frame's supersample
/// factor — `0.5 × 3` reproduces the previous fixed `1.5` at 3× while
/// keeping the on-screen line the same weight when the factor drops to
/// 2× or 1× on a high-DPI device.
const EDGE_HALF_WIDTH_SCREEN_PX: f32 = 0.5;

/// Cache key for the bed-shadow chain. Hashes mesh pointer + matrix
/// per body so a drag (mesh ptr unchanged, matrix shifts) rolls the
/// key and forces the shadow to re-render at the body's new
/// position. Without the matrix term the shadow cache would hit and
/// the silhouette would stick under the body's pre-drag position.
///
/// Quantised to integers (`1e4` factor) to silence trivial fp
/// noise from matrix recomposition.
pub(crate) fn shadow_cache_key(bodies: &[atomartist_lib::geometry::Body]) -> u64 {
    bodies.iter().fold(0u64, |acc, b| {
        let mesh_ptr = b.mesh.vert_properties.as_ptr() as usize as u64;
        let mut k = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ mesh_ptr;
        for &f in &b.matrix {
            let q = (f * 1e4).round() as i64 as u64;
            k = k.wrapping_mul(0x100000001B3) ^ q;
        }
        k
    })
}

#[cfg(test)]
mod shadow_key_tests {
    use super::shadow_cache_key;
    use atomartist_lib::geometry::Body;
    use manifold_rust::types::MeshGL;
    use std::sync::Arc;

    fn body() -> Body {
        let mesh = Arc::new(MeshGL {
            num_prop: 6,
            vert_properties: vec![0.0; 6],
            tri_verts: vec![0, 0, 0],
            ..Default::default()
        });
        Body::from_mesh(mesh)
    }

    #[test]
    fn key_changes_when_a_body_moves() {
        // Mesh data identical, only matrix shifts → shadow cache
        // MUST treat this as a different scene so the silhouette
        // re-rasterises at the new position.
        let a = body();
        let mut b = a.clone();
        b.matrix[12] = 5.0; // translate X
        let k_a = shadow_cache_key(&[a]);
        let k_b = shadow_cache_key(&[b]);
        assert_ne!(k_a, k_b, "matrix shift must roll the shadow key");
    }

    #[test]
    fn key_stable_for_identical_bodies() {
        let a = body();
        let b = a.clone();
        assert_eq!(shadow_cache_key(&[a]), shadow_cache_key(&[b]));
    }
}

/// Model matrix for the body the selection-outline ID prepass
/// rasterises. `index` addresses `bodies` (built in lockstep with the
/// GPU body list by `ensure_body_buffers`). Returns identity when the
/// index is out of range — a defensive fallback that draws the
/// silhouette at the mesh origin rather than panicking.
///
/// This is the seam that keeps the outline glued to its body: the ID
/// prepass shader multiplies each LOCAL mesh vertex by
/// `proj · view · model`, so handing it the body's own matrix is what
/// makes the silhouette translate and rotate with the body. Returning
/// identity here (the prior behaviour) froze the outline at the
/// untransformed mesh position.
fn outline_model_matrix(bodies: &[atomartist_lib::geometry::Body], index: usize) -> [f32; 16] {
    bodies.get(index).map(|b| b.matrix).unwrap_or_else(|| {
        let mut m = [0.0_f32; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m
    })
}

#[cfg(test)]
mod outline_matrix_tests {
    use super::outline_model_matrix;
    use atomartist_lib::geometry::Body;
    use manifold_rust::types::MeshGL;
    use std::sync::Arc;

    fn body_at(tx: f32) -> Body {
        let mesh = Arc::new(MeshGL {
            num_prop: 6,
            vert_properties: vec![0.0; 6],
            tri_verts: vec![0, 0, 0],
            ..Default::default()
        });
        let mut m = [0.0_f32; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[12] = tx;
        Body::from_mesh(mesh).with_matrix(m)
    }

    #[test]
    fn outline_uses_the_selected_bodys_matrix_not_identity() {
        // Two bodies translated to different X. The outline MVP must
        // pick up the *selected* body's translation — the regression
        // that detached the outline used identity (tx = 0) for every
        // body regardless of where it had been moved.
        let bodies = [body_at(3.0), body_at(-7.0)];
        assert_eq!(outline_model_matrix(&bodies, 0)[12], 3.0);
        assert_eq!(outline_model_matrix(&bodies, 1)[12], -7.0);
    }

    #[test]
    fn out_of_range_index_falls_back_to_identity() {
        let bodies = [body_at(9.0)];
        let m = outline_model_matrix(&bodies, 5);
        assert_eq!(m[12], 0.0, "fallback must not inherit a stale translation");
        assert_eq!(m[0], 1.0);
        assert_eq!(m[15], 1.0);
    }
}

impl WgpuCustomRender for WgpuSceneRenderer {
    fn render(&mut self, ctx: WgpuCustomRenderCtx<'_>) {
        // A collapsed or fully clipped pane has no visible scene to render.
        if agg_view3d::viewport::ViewportLayout::new(
            ctx.screen_rect, ctx.target_size, ctx.parent_clip,
        ).is_none() {
            return;
        }
        let t_total = web_time::Instant::now();
        let t_ensure = web_time::Instant::now();
        self.ensure_state(ctx.device, ctx.queue, ctx.surface_format);
        let ensure_ms = elapsed_ms(t_ensure);

        // On-screen pixel size of the viewport widget rect. The
        // offscreen scene targets are allocated at `SSAA_SCALE ×` this
        // (see `ensure_framebuffer`); the final composite box-filters
        // them back down to this rect.
        let screen_w = ctx.screen_rect.width.max(1.0) as u32;
        let screen_h = ctx.screen_rect.height.max(1.0) as u32;
        // Keep `viewport_size` in lockstep with the on-screen rect from
        // `ctx.screen_rect` — it feeds the projection's aspect ratio.
        // Without this assignment the field stays at its `(0, 0)`
        // initial value forever and the aspect ratio never tracks a
        // window resize / splitter drag.
        self.viewport_size = (screen_w, screen_h);

        let t_fb = web_time::Instant::now();
        // Pass the on-screen size — `ensure_framebuffer` picks this
        // device's supersample factor and multiplies by it to size the
        // oversized scene targets.
        self.ensure_framebuffer(ctx.device, screen_w, screen_h);
        let fb_ms = elapsed_ms(t_fb);

        // Supersample dimensions — all scene render passes set their
        // viewport / scissor / resolution uniform to these so
        // pixel-space effects (outline width, fragment derivatives)
        // scale with the oversized buffer. Read after
        // `ensure_framebuffer`, which is what chooses the factor.
        let ssaa = self.ssaa_scale();
        let fb_w = screen_w * ssaa;
        let fb_h = screen_h * ssaa;
        let t_mesh = web_time::Instant::now();
        let body_buffer_realloc = self.ensure_body_buffers(ctx.device, ctx.queue);
        // Rebuild the per-pipeline body bind groups whenever the
        // underlying uniform buffer reallocates — the bind group
        // resource pointer would otherwise dangle. Cheap on stable
        // body counts (no rebuild) and at worst once per body-count
        // growth (powers of two).
        if body_buffer_realloc {
            if let Some(s) = &mut self.state {
                if let Some(buf) = s.body_uniforms.buffer.as_ref() {
                    let buf_clone = buf.clone();
                    s.opaque.rebuild_body_bg(ctx.device, &buf_clone);
                    s.dual_peel.rebuild_body_bg(ctx.device, &buf_clone);
                    s.bed.rebuild_body_bg(ctx.device, &buf_clone);
                }
            }
        }
        let mesh_ms = elapsed_ms(t_mesh);

        // Forward theme inputs to the bed before any pass runs — these
        // are cheap (no-ops when unchanged) and let the bed grid /
        // composite-shadow chain track the active theme without extra
        // plumbing in the host widget.
        let grid_line = self.grid_line_color;
        let grid_fill = self.grid_fill_color;
        let grid_dark = self.grid_dark_mode;
        if let Some(s) = &mut self.state {
            s.bed
                .set_colors(ctx.device, ctx.queue, grid_line, grid_fill);
            s.bed.set_dark_mode(grid_dark);
        }

        let s = match &self.state {
            Some(s) => s,
            None => return,
        };
        let fb = match &s.framebuffer {
            Some(fb) => fb,
            None => return,
        };
        let scene_depth_view = match &s.scene_depth {
            Some((_, v)) => v,
            None => return,
        };
        let scene_depth_color_view = match &s.scene_depth_color {
            Some((_, v)) => v,
            None => return,
        };
        let peel_targets = match &s.peel_targets {
            Some(t) => t,
            None => return,
        };
        let scene_fb = match &s.scene_fb {
            Some(fb) => fb,
            None => return,
        };
        let scene_view = scene_fb.render_view();

        let aspect = screen_w as f32 / screen_h.max(1) as f32;
        let view = Mat4::from_cols_array(&self.camera.view_matrix());
        let proj = Mat4::from_cols_array(&self.camera.projection_matrix(aspect));

        let mvp = (proj * view).to_cols_array();
        let proj_arr = proj.to_cols_array();
        let view_arr = view.to_cols_array();
        let l0 = normalize3(self.light_dir);
        let l1 = normalize3(self.light_dir1);
        let to_vec4 = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        let uniforms = Uniforms {
            proj: proj_arr,
            view: view_arr,
            light_dir0: to_vec4(l0),
            light_dir1: to_vec4(l1),
            light_diffuse0: to_vec4(self.light_diffuse0),
            light_specular0: to_vec4(self.light_specular0),
            light_ambient0: to_vec4(self.light_ambient0),
            light_diffuse1: to_vec4(self.light_diffuse1),
            light_specular1: to_vec4(self.light_specular1),
            global_ambient: to_vec4(self.global_ambient),
            material_specular: to_vec4(self.material_specular),
            base_color: self.base_color,
            // params.y = wireframe half-line width in framebuffer px
            // for the edge modes, folded into the surface shaders.
            // Scaled by the frame's supersample factor so the line keeps
            // a constant on-screen weight at any factor.
            params: [
                self.shininess,
                EDGE_HALF_WIDTH_SCREEN_PX * ssaa as f32,
                0.0,
                0.0,
            ],
            // `resolution.z` carries the dual-peel discard bias, paired
            // with the depth format the device supports (1e-5 for 32-bit
            // depth, 1e-3 for the half-float fallback). The opaque /
            // outline / gizmo shaders ignore `.z`.
            resolution: [
                fb_w as f32,
                fb_h as f32,
                super::depth_peel::peel_bias(ctx.device),
                0.0,
            ],
            // Wire colour for the folded-in wireframe (dark grey for
            // Outlines / Polygons, red for Non-Manifold). Only takes
            // effect where the per-vertex hint is non-zero.
            wire_color: self.render_style.edge_color(),
        };
        s.opaque.write_scene_uniforms(ctx.queue, &uniforms);
        // Suppress an unused warning until the cast_slice import is
        // referenced again (kept here so future per-frame uploads have
        // the helper in scope).
        let _ = cast_slice::<f32, u8>;

        // ── Pass 0: refresh the bed composite (grid + contact shadow) ──────
        //
        // Multi-body bed shadow: every body casts. Same dynamic
        // uniform buffer feeds the shadow caster shader's per-body
        // model matrix, so each body's silhouette appears at its
        // world-space position. NodeDesigner's contact-shadows.js
        // does the equivalent — every transparentGroup mesh is
        // material-swapped to the shadow caster and rendered into a
        // single shadow texture before the blur + composite.
        let t_bed_composite = web_time::Instant::now();
        let mut bed_ran_chain = false;
        if self.draw_grid {
            let shadow_bodies: Vec<super::body_uniform::BodyDrawHandle> = s
                .bodies_gpu
                .iter()
                .enumerate()
                .filter(|(_, b)| b.vertex_count > 0)
                .map(|(i, b)| super::body_uniform::BodyDrawHandle {
                    vbuf: &b.vbuf,
                    cbuf: &b.cbuf,
                    hbuf: &b.hbuf,
                    vertex_count: b.vertex_count,
                    body_index: i as u32,
                })
                .collect();
            let shadow_caster_key = shadow_cache_key(&self.bodies);
            bed_ran_chain = s.bed.render_to_composite(
                ctx.device,
                ctx.queue,
                ctx.encoder,
                &shadow_bodies,
                shadow_caster_key,
                // Locked to 0 alongside `bed_render_z` while the
                // bed-Z offset is reworked.
                0.0,
            );
        }
        let bed_composite_ms = elapsed_ms(t_bed_composite);

        // ── Pass 1: opaque scene — bed + mesh-depth-only ─────────
        // Every render mode draws the shaded surface — the edge modes
        // overlay a wireframe on top of it and Overhang recolours it
        // (via the cbuf), matching MatterCAD's `ShouldRenderFilledSurface`
        // (true for all modes except the dropped Hidden / Wireframe).
        {
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("atomartist scene opaque"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: fb.render_view(),
                        resolve_target: None, // SSAA: downsample is a later blit
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: scene_depth_color_view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 1.0,
                                g: 0.0,
                                b: 0.0,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, fb_w as f32, fb_h as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, fb_w, fb_h);
            {
                // ONLY opaque bodies render here — fully shaded, colour +
                // depth, depth-tested like any normal solid mesh. This
                // depth is the "opaque depth" the peel discards behind.
                //
                // Translucent bodies are deliberately NOT drawn in this
                // pass: they must not write the opaque depth, or the
                // peel's reject-behind-opaque test would treat each
                // translucent body's own front surface as opaque and
                // discard everything behind it (collapsing it to a single
                // front layer — the black/white splotch failure). Their
                // depth range is instead seeded by the peel's own init
                // pass, and their colour comes from the peel. MatterCAD
                // likewise keeps transparent geometry out of the opaque
                // depth. `body_index` indexes the body's uniform slot.
                for (body_index, body) in s.bodies_gpu.iter().enumerate() {
                    if body.vertex_count == 0 || !body.opaque {
                        continue;
                    }
                    s.opaque.draw_body(
                        &mut pass,
                        &body.vbuf,
                        &body.cbuf,
                        &body.hbuf,
                        body.vertex_count,
                        body_index as u32,
                    );
                }
            }

            // The bed goes LAST in this pass, after the opaque bodies —
            // it is a transparent surface, exactly like MatterCAD's
            // `RenderTransparentAlphaBlend` bed command. Drawing it
            // here means:
            //
            //   * it depth-tests (`Less`) against the opaque geometry,
            //     so anything solid standing on the bed hides it
            //     rather than being crossed by grid lines;
            //   * it never depth-writes, so it can't occlude the
            //     passes that follow;
            //   * it stays out of the R32Float opaque-depth reference,
            //     so the dual-peel chain doesn't clip translucent
            //     layers against a translucent floor;
            //   * a body *below* the bed blends through it, because
            //     the bed's own fill alpha is what covers it.
            if self.draw_grid {
                let bed_z = self.bed_render_z();
                s.bed.draw_bed(ctx.queue, &mut pass, mvp, bed_z);
            }
        }

        // ── Pass 2: dual depth-peeling chain ──────────────────────────────
        // Only translucent bodies are peeled — opaque bodies were already
        // drawn (shaded, depth-tested) in Pass 1 and composite in via the
        // resolve's `scene_color`. `body_index` still indexes the shared
        // uniform slot, so the peel reads each translucent body's own
        // model / colour.
        let t_peel = web_time::Instant::now();
        let body_handles: Vec<BodyDrawHandle> = s
            .bodies_gpu
            .iter()
            .enumerate()
            .filter(|(_, b)| b.vertex_count > 0 && !b.opaque)
            .map(|(i, b)| BodyDrawHandle {
                vbuf: &b.vbuf,
                cbuf: &b.cbuf,
                hbuf: &b.hbuf,
                vertex_count: b.vertex_count,
                body_index: i as u32,
            })
            .collect();
        let peel_uniforms: PeelUniforms = uniforms;
        let iterations = iteration_count(DEFAULT_LAYERS as i32);
        s.dual_peel.execute_chain(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            peel_targets,
            scene_depth_color_view,
            fb.render_view(),
            scene_view,
            &body_handles,
            &peel_uniforms,
            iterations,
        );
        let peel_ms = elapsed_ms(t_peel);

        // ── Pass 2.5: post-process selection outline ─────────────────────
        //
        // Multi-body outline: phase-1 outlines just the first body
        // (the original single-mesh behaviour). Full multi-body
        // outline — every selected body contributes its silhouette
        // to the same ID texture — lands in a follow-up. The
        // outline pipeline needs the same body-uniform binding as
        // opaque + peel before it can iterate bodies.
        // Selection outline shows in every render mode (MatterCAD rims
        // the selected body regardless of view style).
        let want_outline = self.outline_enabled && !s.bodies_gpu.is_empty();
        if want_outline {
            // Pick the body to outline: host-supplied index (matches
            // the body whose origin == active selection), or the
            // first body when no index was set / out of range. The
            // selection state lives on the host side (viewport
            // `ViewportInputs::selection`), so the renderer never
            // looks up origin → body itself. `self.bodies` and
            // `s.bodies_gpu` are built in lockstep by
            // `ensure_body_buffers`, so this index addresses the same
            // body in both.
            let outline_idx = self
                .outline_body_index
                .filter(|&i| i < s.bodies_gpu.len())
                .unwrap_or(0);
            let outline_body = s.bodies_gpu.get(outline_idx);
            if let (Some(body), Some(outline_targets)) = (outline_body, &s.outline_targets)
            {
                // The ID prepass rasterises the selected mesh's LOCAL
                // vertices, so its MVP must fold in that body's model
                // matrix — exactly like the opaque + peel passes, which
                // apply the matrix per-body in the shader. Without it
                // the silhouette renders at the mesh's untransformed
                // origin and the outline detaches from the body the
                // moment it's translated or rotated.
                let model =
                    Mat4::from_cols_array(&outline_model_matrix(&self.bodies, outline_idx));
                let outline_mvp = (proj * view * model).to_cols_array();
                let outline_u = OutlineUniforms {
                    mvp: outline_mvp,
                    outline_color: self.outline_color,
                    resolution: [fb_w as f32, fb_h as f32, 0.0, 0.0],
                    params: [self.outline_width.max(1.0), 0.35, 0.0, 0.0],
                };
                s.post_outline.execute(
                    ctx.device,
                    ctx.queue,
                    ctx.encoder,
                    &outline_u,
                    outline_targets,
                    scene_depth_color_view,
                    scene_view,
                    post_outline::pipelines_mesh::Mesh {
                        vbuf: &body.vbuf,
                        vertex_count: body.vertex_count,
                    },
                    (fb_w, fb_h),
                );
            }
        }

        // The render-mode wireframe is no longer a separate pass — it's
        // folded into the opaque + dual-peel surface shaders (see
        // `wire_blend`), so the edges share the surface's exact depth and
        // can't z-fight it. Nothing to draw here.

        // ── Pass 2.6: gizmos ─────────────────────────────────────────────
        for gizmo in &self.gizmo_lines {
            let model = gizmo
                .matrix
                .as_ref()
                .map(Mat4::from_cols_array)
                .unwrap_or(Mat4::IDENTITY);
            let gmvp = (proj * view * model).to_cols_array();
            s.gizmo_pipelines.execute(
                ctx.device,
                ctx.encoder,
                gizmo,
                gmvp,
                scene_view,
                scene_depth_view,
                (fb_w, fb_h),
            );
        }
        // Filled-triangle gizmos — handle meshes for the control
        // gizmos. Share the same pipeline pair as the line gizmos but
        // route through the TriangleList variant with back-face culling.
        for gizmo in &self.gizmo_triangles {
            let model = gizmo
                .matrix
                .as_ref()
                .map(Mat4::from_cols_array)
                .unwrap_or(Mat4::IDENTITY);
            let gmvp = (proj * view * model).to_cols_array();
            s.gizmo_pipelines.execute_tri(
                ctx.device,
                ctx.encoder,
                gizmo,
                gmvp,
                scene_view,
                scene_depth_view,
                (fb_w, fb_h),
            );
        }

        // ── Pass 3: box-downsample the SSAA scene onto the 2-D target ─────
        //
        // `scene_fb` is `ssaa ×` the on-screen rect in HDR
        // (SAMPLE_FORMAT). `blit_downsample_to` picks the kernel that
        // matches this frame's factor — the 9-tap 3×3 box at 3×, a
        // single bilinear tap (which IS the exact 2×2 box) at 2×, and a
        // plain copy at 1× — then writes to the surface-format 2-D
        // target (the hardware encodes linear→sRGB on store). One pass,
        // correctly filtered at every factor.
        let t_blit = web_time::Instant::now();
        scene_fb.blit_downsample_to(
            ctx.device,
            ctx.queue,
            ctx.encoder,
            ctx.target_view,
            ctx.target_size,
            ctx.screen_rect,
            ctx.parent_clip,
            ctx.pipelines,
            ssaa,
        );
        let blit_ms = elapsed_ms(t_blit);

        let total_ms = elapsed_ms(t_total);
        log_scene_timings(SceneTimings {
            total_ms,
            ensure_ms,
            fb_ms,
            mesh_ms,
            bed_composite_ms,
            bed_ran_chain,
            peel_ms,
            blit_ms,
        });
    }
}
