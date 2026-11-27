; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=x2000 -mattr=+fp64,+msa < %s | FileCheck %s
; RUN: llc -mtriple=mipsel-linux-gnu -mcpu=mips32r5 -mattr=+fp64,+msa,+x2000 < %s | FileCheck %s
;
; On X2000, ftrunc_s.w implements saturation and maps NaN to zero.
; A four-byte alignment is sufficient for an MSA word-vector load and store.

define void @sat_f32_i32(ptr %dst, ptr %src) {
; CHECK-LABEL: sat_f32_i32:
; CHECK: ld.w
; CHECK: ftrunc_s.w
; CHECK: st.w
  %x = load <4 x float>, ptr %src, align 4
  %v = call <4 x i32> @llvm.fptosi.sat.v4i32.v4f32(<4 x float> %x)
  store <4 x i32> %v, ptr %dst, align 4
  ret void
}
