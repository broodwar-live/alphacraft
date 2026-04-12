/// Game state → tensor encoding.
///
/// Encodes the current BWAPI game state into fixed-size tensors suitable for neural network input.
///
/// Feature planes (spatial, over the map grid):
///   - Terrain: walkability, buildability, height levels
///   - Visibility: explored, currently visible, fog of war
///   - Own units: one-hot by unit type, health fraction
///   - Enemy units: one-hot by unit type, health fraction (visible only)
///   - Resources: mineral fields, vespene geysers, amounts
///
/// Entity features (per-unit vector):
///   - Unit type (embedded), position, health/shields/energy fractions
///   - Current order, order target position
///   - Cooldown remaining, loaded status
///
/// Scalar features:
///   - Minerals, gas, supply used/available
///   - Frame count, game phase estimate
///   - Upgrade/research completion status
