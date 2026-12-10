#pragma once

// MSVC only exposes M_PI (and friends) from <cmath> when _USE_MATH_DEFINES is
// defined before the first include of the math header, so every test that needs
// PI includes this instead of <cmath> directly.
#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif
#include <cmath>