// RUN: %clang --target=mipsel-linux-gnu -march=x2000 -mmsa -c -### %s 2>&1 | FileCheck %s --check-prefix=DRIVER
// RUN: %clang --target=mipsel-linux-gnu -march=x2000 -mmsa -E -dM %s | FileCheck %s --check-prefix=MACROS
//
// DRIVER: "-target-cpu" "x2000"
// DRIVER-DAG: "-target-feature" "+msa"
// DRIVER-DAG: "-target-abi" "o32"
// MACROS-DAG: #define __mips_isa_rev 5
// MACROS-DAG: #define __mips_msa 1
