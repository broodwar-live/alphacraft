/// Model output → BWAPI command translation.
///
/// The model produces a hierarchical action:
///
/// Macro actions (evaluated every N frames):
///   - Build unit/structure (what, where)
///   - Research/upgrade (what)
///   - Expand (location)
///   - Set rally point
///   - Adjust worker distribution
///
/// Micro actions (evaluated every frame during combat):
///   - Move unit/group to position
///   - Attack target
///   - Use ability (stim, storm, burrow, etc.)
///   - Retreat / regroup
///
/// The action decoder validates commands against current game state
/// (e.g., sufficient resources, tech requirements met, unit exists)
/// and falls back to no-op for invalid actions.
