//! Oxford CS1 bases for the snapshot export (the reader is upstream's: scan.zig).
//! Engine q: sample -> master crystal. Oxford q: CS1 -> Oxford crystal.
const std = @import("std");
const rot = @import("rot.zig");

/// Fixed engine-sample -> Oxford CS1 components for the verified convention.
pub fn sampleBasis() rot.Quat {
    return rot.so3Exp(.{ 0, 0, std.math.pi / 2.0 });
}

/// Oxford crystal -> master crystal. Only source-verified Cartesian conventions
/// and validated orthogonal/conventional hexagonal cells are enabled initially.
pub fn crystalBasis(frame: @import("master.zig").CrystalFrame, lattice: [6]f64) !rot.Quat {
    if (frame != .x_a_z_cstar) return error.UnknownMasterCrystalConvention;
    for (lattice) |x| if (!std.math.isFinite(x) or x <= 0) return error.InvalidMasterLattice;
    const a90 = @abs(lattice[3] - 90) < 1e-4;
    const b90 = @abs(lattice[4] - 90) < 1e-4;
    if (a90 and b90 and @abs(lattice[5] - 90) < 1e-4) return rot.quat_identity;
    if (a90 and b90 and @abs(lattice[5] - 120) < 1e-4 and @abs(lattice[0] - lattice[1]) < 1e-5 * lattice[0])
        return rot.so3Exp(.{ 0, 0, std.math.pi / 6.0 });
    return error.UnsupportedMasterCrystalSetting;
}

test "Oxford crystal conversion is per convention and cell setting" {
    const q = try crystalBasis(.x_a_z_cstar, .{ 2.95, 2.95, 4.68, 90, 90, 120 });
    const v = rot.qapply(q, .{ 1, 0, 0 });
    try std.testing.expectApproxEqAbs(@sqrt(3.0) / 2.0, v[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.5, v[1], 1e-12);
    try std.testing.expectEqual(rot.quat_identity, try crystalBasis(.x_a_z_cstar, .{ 4.1, 4.1, 4.1, 90, 90, 90 }));
    try std.testing.expectError(error.UnknownMasterCrystalConvention, crystalBasis(.unknown, .{ 2.95, 2.95, 4.68, 90, 90, 120 }));
    try std.testing.expectError(error.UnsupportedMasterCrystalSetting, crystalBasis(.x_a_z_cstar, .{ 2.95, 3.0, 4.68, 90, 105, 90 }));
}
