/// Main BWAPI bot client — handles game events and delegates to the ML bridge.

#include <iostream>

// TODO: Include BWAPI headers once environment is set up
// #include <BWAPI.h>
// #include "bridge.h"
// #include "features.h"
// #include "actions.h"

/// Entry point for the BWAPI AI module.
///
/// The bot follows this loop each game frame:
///   1. Encode current game state into feature tensors (features.cpp)
///   2. Send tensors to Python model via shared memory bridge (bridge.cpp)
///   3. Receive action decisions from the model
///   4. Translate actions into BWAPI commands (actions.cpp)

int main() {
    std::cout << "alphacraft-agent: awaiting BWAPI integration\n";
    return 0;
}
