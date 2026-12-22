package render

// The SH basis past the DC, as cpu.sh_basis64: training's (train/sh.odin) and
// the viewer's (render/project.odin).
SH_BASIS_WGSL :: `
const C1: f32 = 0.4886025119029199;
const C2 = array<f32, 5>(1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396);
const C3 = array<f32, 7>(-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435);

fn coeffs(degree: u32) -> u32 {
	return select(select(select(15u, 8u, degree == 2u), 3u, degree == 1u), 0u, degree == 0u);
}

// cpu.sh_basis64
fn basis(d: vec3<f32>, degree: u32) -> array<f32, 15> {
	var b: array<f32, 15>;
	let x = d.x; let y = d.y; let z = d.z;
	b[0] = -C1 * y; b[1] = C1 * z; b[2] = -C1 * x;
	if (degree >= 2u) {
		let xx = x * x; let yy = y * y; let zz = z * z;
		b[3] = C2[0] * x * y;
		b[4] = C2[1] * y * z;
		b[5] = C2[2] * (2.0 * zz - xx - yy);
		b[6] = C2[3] * x * z;
		b[7] = C2[4] * (xx - yy);
		if (degree >= 3u) {
			b[8] = C3[0] * y * (3.0 * xx - yy);
			b[9] = C3[1] * x * y * z;
			b[10] = C3[2] * y * (4.0 * zz - xx - yy);
			b[11] = C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
			b[12] = C3[4] * x * (4.0 * zz - xx - yy);
			b[13] = C3[5] * z * (xx - yy);
			b[14] = C3[6] * x * (xx - 3.0 * yy);
		}
	}
	return b;
}
`
