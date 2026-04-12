/// Shared memory bridge between the C++ BWAPI client and the Python training/inference process.
///
/// Communication protocol:
///   - Observation buffer: agent writes encoded game state tensors
///   - Action buffer: Python model writes action decisions
///   - Synchronization via lock-free ring buffer or named semaphores
///
/// For training: Python drives the loop (requests observations, sends actions).
/// For inference: agent drives the loop (sends observations, awaits actions with timeout).
