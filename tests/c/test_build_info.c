#include <stdio.h>

#include "tq/build_info.h"
#include "tq_check.h"

int main(void)
{
    printf("build target: %s\n", tq_build_target());

    /* dotprod is an extension of NEON, so it can never be on without it. */
    TQ_CHECK_EQ_INT("dotprod implique neon", !tq_has_dotprod() || tq_has_neon(), 1);

#ifdef TQ_EXPECT_DOTPROD
    /* Set by CI: 1 on the aarch64 job built with -mcpu=cortex-a76, 0 on x86. */
    TQ_CHECK_EQ_INT("dotprod active comme attendu", tq_has_dotprod(), TQ_EXPECT_DOTPROD);
#endif

    return tq_check_report("test_build_info");
}
