//! AtomArtist's camera lock and completion callback for the shared CAD cube.
use std::sync::{Arc, Mutex};

use agg_gui::{DrawCtx, Event, EventResult, HAnchor, Rect, Size, VAnchor, Widget, WidgetBase};
use agg_gui::widgets::tumble_cube::HitData;
use agg_view3d::navigation::{OrbitCube, TUMBLE_CUBE_SIZE};
use super::cube_geometry::Face;
use crate::camera::OrbitCamera;

pub struct TumbleCubeInputs {
    pub camera: Arc<Mutex<OrbitCamera>>,
    pub animation_completed: Option<Arc<dyn Fn() + Send + Sync>>,
}

pub struct TumbleCubeWidget {
    bounds: Rect,
    children: Vec<Box<dyn Widget>>,
    base: WidgetBase,
    inputs: TumbleCubeInputs,
    cube: OrbitCube,
}

impl TumbleCubeWidget {
    pub fn new(inputs: TumbleCubeInputs) -> Self {
        let size = Size::new(TUMBLE_CUBE_SIZE, TUMBLE_CUBE_SIZE);
        Self {
            bounds: Rect::default(),
            children: Vec::new(),
            base: WidgetBase::new().with_h_anchor(HAnchor::FIT).with_v_anchor(VAnchor::FIT)
                .with_min_size(size).with_max_size(size),
            inputs,
            cube: OrbitCube::default(),
        }
    }

    pub fn orient_to_face(&mut self, face: Face) {
        let camera = self.inputs.camera.lock().unwrap();
        self.cube.orient_to_hit(&camera, HitData::new(face as usize, 4, &[]));
    }

    pub fn animation_active(&self) -> bool {
        self.cube.animating()
    }

    pub fn step_animation_for_test(&mut self, seconds: f32) -> bool {
        let changed = self.cube.step(&mut self.inputs.camera.lock().unwrap(), seconds);
        self.notify_completion(changed);
        changed
    }

    // Callbacks can read the camera, so release the lock first.
    fn notify_completion(&self, changed: bool) {
        if changed && !self.cube.animating() {
            if let Some(cb) = &self.inputs.animation_completed { cb(); }
        }
    }
}

impl Widget for TumbleCubeWidget {
    fn bounds(&self) -> Rect { self.bounds }
    fn set_bounds(&mut self, b: Rect) { self.bounds = b; }
    fn children(&self) -> &[Box<dyn Widget>] { &self.children }
    fn children_mut(&mut self) -> &mut Vec<Box<dyn Widget>> { &mut self.children }
    fn type_name(&self) -> &'static str { "TumbleCubeWidget" }
    fn id(&self) -> Option<&str> { Some("tumble-cube") }
    fn h_anchor(&self) -> HAnchor { self.base.h_anchor }
    fn v_anchor(&self) -> VAnchor { self.base.v_anchor }
    fn min_size(&self) -> Size { self.base.min_size }
    fn max_size(&self) -> Size { self.base.max_size }
    fn widget_base(&self) -> Option<&WidgetBase> { Some(&self.base) }

    fn layout(&mut self, available: Size) -> Size {
        // Fixed 100×100 square — matches MatterCAD's `TumbleCubeControl`
        // size (`100 * GuiWidget.DeviceScale`).
        let w = available.width.clamp(10.0, TUMBLE_CUBE_SIZE);
        let h = available.height.clamp(10.0, TUMBLE_CUBE_SIZE);
        let side = w.min(h);
        self.bounds = Rect::new(0.0, 0.0, side, side);
        Size::new(side, side)
    }

    fn paint(&mut self, ctx: &mut dyn DrawCtx) {
        let mut camera = self.inputs.camera.lock().unwrap();
        let changed = self.cube.advance(&mut camera);
        let snapshot = camera.clone();
        drop(camera);
        self.notify_completion(changed);
        self.cube.paint(ctx, &snapshot, self.bounds);
    }

    fn on_event(&mut self, event: &Event) -> EventResult {
        self.cube.on_event(&mut self.inputs.camera.lock().unwrap(), self.bounds, event)
    }
}

#[cfg(test)]
#[path = "widget_tests.rs"]
mod widget_tests;
