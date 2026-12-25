/* santa_bench.h: keep a timing loop honest. AI-assisted (Claude), human review required.

   A loop that calls a pure function on the same input again and again measures nothing if the compiler
   computes the result once and keeps only the stores: Day 8's v2 measured 52 cycles and 152 instructions
   per call under Apple clang, for work of about 800 cycles (the loop had an asm memory clobber after the
   call, which does not stop this: the input pointer never changed and the output was a local array).

       for (int i = 0; i < reps; i++) {
           SANTA_OPAQUE(text);      // the input may have changed: the call can't be hoisted out of the loop
           solve(text, out);
           SANTA_USE(out);          // the output is used: the call can't be dropped
       }

   SANTA_OPAQUE takes an lvalue (a pointer or an integer) and makes its value unknown to the compiler;
   SANTA_USE takes a pointer whose pointee must be computed. Both cost nothing at run time.
   `santa bench judge --instructions-column` flags a variant whose instructions per call collapse. */
#ifndef SANTA_BENCH_H
#define SANTA_BENCH_H
#define SANTA_OPAQUE(x) __asm__ volatile("" : "+r"(x) :: "memory")
#define SANTA_USE(p) __asm__ volatile("" :: "r"(p) : "memory")
#endif
