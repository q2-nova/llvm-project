//===-- MipsTargetTransformInfo.cpp - Mips specific TTI ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MipsTargetTransformInfo.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"

using namespace llvm;

bool MipsTTIImpl::hasDivRemOp(Type *DataType, bool IsSigned) const {
  EVT VT = TLI->getValueType(DL, DataType);
  return TLI->isOperationLegalOrCustom(IsSigned ? ISD::SDIVREM : ISD::UDIVREM,
                                       VT);
}

bool MipsTTIImpl::isLSRCostLess(const TargetTransformInfo::LSRCost &C1,
                                const TargetTransformInfo::LSRCost &C2) const {
  // MIPS specific here are "instruction number 1st priority".
  // If we need to emit adds inside the loop to add up base registers, then
  // we need at least one extra temporary register.
  unsigned C1NumRegs = C1.NumRegs + (C1.NumBaseAdds != 0);
  unsigned C2NumRegs = C2.NumRegs + (C2.NumBaseAdds != 0);
  return std::tie(C1.Insns, C1NumRegs, C1.AddRecCost, C1.NumIVMuls,
                  C1.NumBaseAdds, C1.ScaleCost, C1.ImmCost, C1.SetupCost) <
         std::tie(C2.Insns, C2NumRegs, C2.AddRecCost, C2.NumIVMuls,
                  C2.NumBaseAdds, C2.ScaleCost, C2.ImmCost, C2.SetupCost);
}

//===----------------------------------------------------------------------===//
// Ingenic X2000 (XBurst II) vectorization costs.
//
// Reciprocal-throughput costs in units of 0.5 cycles: the X2000 issues two
// instructions per cycle, so a scalar addu is 1. Each IR operation is priced
// by the instructions this backend selects for it, weighted with timings
// measured on the core at 1.2 GHz (the Q2 player's docs/x2000-msa.md):
//
//   addv/subv/min/max/ceq/clt/cle .b/.h/.w, mulv.b        0.5 cycles    1
//   addv.d, mulv.h/.w, fadd.w, fsub.w, fmul.w             0.6           1
//   logic, shifts, bsel, shf, vshf, ilv*, pck*, splati,
//   fill, copy_s, insert, insve, fcmp, fmax, conversions  1.0           2
//   fadd.d 2.0, fmul.d 4.0, mulv.d 4.0                                  4, 8, 8
//   fdiv.w 60, fdiv.d 56, div_s.w 66, fsqrt 56                          120, 112, 132, 112
//   ld 1.0 aligned, 1.5 unaligned; st 1.0 to 2.0                        2, 3; 2, 3
//   GPR to vector and back: 7 cycles of latency for the pair
//
// A move between a GPR and a vector register is priced at 4, above its
// throughput cost of 2, because it puts 3.5 cycles on the dependency path
// and the vectorizers have no latency term.
//
// Costs marked "lowering" are high because the backend scalarizes the
// operation, not because the core lacks an instruction for it.
//===----------------------------------------------------------------------===//

namespace {
// Units of 0.5 cycles.
const unsigned X2000Cross = 4; // insert, fill from a GPR
// copy_s to a GPR. Its consumer is scalar code that usually continues a
// dependency chain, so it is priced at its latency (3.5 cycles), not its
// throughput: on the Q2 a Paeth filter vectorized across the channels of
// one pixel, with 48 extracts, made PNG decoding 1.03 times slower.
const unsigned X2000Extract = 7;
const unsigned X2000Op2 = 2;   // any 1.0-cycle MSA instruction
} // namespace

/// Added to each operation on a vector shorter than a register. Such a
/// vector does a quarter to a half of a register's work at the full MSA
/// latency (3 cycles against 1 for the scalar instruction), and reaches and
/// leaves the register through GPRs. The SLP vectorizer builds them across
/// the 3 or 4 channels of one pixel; when the next pixel depends on the
/// result (PNG's Paeth filter) the loop runs at the vector latency. On the
/// Q2 that made PNG decoding 1.03 times slower.
static unsigned shortVectorPenalty(const DataLayout &DL, Type *Ty) {
  auto *VTy = dyn_cast<FixedVectorType>(Ty);
  return VTy && DL.getTypeSizeInBits(VTy).getFixedValue() < 128 ? 1 : 0;
}

bool MipsTTIImpl::useX2000Costs() const {
  return ST->isX2000() && ST->hasMSA();
}

bool MipsTTIImpl::isMSAType(Type *Ty, InstructionCost &Parts, MVT &VT) const {
  if (!Ty->isVectorTy() || isa<ScalableVectorType>(Ty))
    return false;
  std::pair<InstructionCost, MVT> LT = getTypeLegalizationCost(Ty);
  if (!LT.first.isValid() || !LT.second.isVector() ||
      !LT.second.is128BitVector())
    return false;
  switch (LT.second.SimpleTy) {
  case MVT::v16i8:
  case MVT::v8i16:
  case MVT::v4i32:
  case MVT::v2i64:
  case MVT::v4f32:
  case MVT::v2f64:
    break;
  default:
    return false;
  }
  Parts = LT.first;
  VT = LT.second;
  return true;
}

TypeSize
MipsTTIImpl::getRegisterBitWidth(TargetTransformInfo::RegisterKind K) const {
  if (useX2000Costs() && K == TargetTransformInfo::RGK_FixedWidthVector)
    return TypeSize::getFixed(128);
  return BaseT::getRegisterBitWidth(K);
}

unsigned MipsTTIImpl::getNumberOfRegisters(unsigned ClassID) const {
  // Class 1 is the vector class of the default getRegisterClassForType.
  if (useX2000Costs() && ClassID == 1)
    return 32;
  return BaseT::getNumberOfRegisters(ClassID);
}

unsigned MipsTTIImpl::getMaxInterleaveFactor(ElementCount VF,
                                             bool HasUnorderedReductions) const {
  if (!useX2000Costs() || VF.isScalar())
    return BaseT::getMaxInterleaveFactor(VF, HasUnorderedReductions);
  // MSA integer and .w float operations have 3 to 4 cycles of latency at
  // two per cycle: a reduction with one load per step reaches the load rate
  // with 4 chains. Other loops gain nothing from more than 2.
  return HasUnorderedReductions ? 4 : 2;
}

bool MipsTTIImpl::shouldMaximizeVectorBandwidth(
    TargetTransformInfo::RegisterKind K) const {
  // Choose the vector factor that fills a register with the smallest
  // element type of a loop. The factor of the widest type leaves the
  // narrow loads and stores shorter than a register, which this backend
  // moves through the stack and GPRs.
  return useX2000Costs() && K == TargetTransformInfo::RGK_FixedWidthVector;
}

unsigned MipsTTIImpl::getCacheLineSize() const {
  return useX2000Costs() ? 32 : BaseT::getCacheLineSize();
}

bool MipsTTIImpl::prefersVectorizedAddressing() const {
  // There is no gather: an address in a vector lane crosses to a GPR.
  return useX2000Costs() ? false : BaseT::prefersVectorizedAddressing();
}

bool MipsTTIImpl::preferEpilogueVectorization(ElementCount Iters) const {
  // The player locks its code in memory; a second vector loop per loop is
  // not worth its size.
  return useX2000Costs() ? false : BaseT::preferEpilogueVectorization(Iters);
}

InstructionCost MipsTTIImpl::getArithmeticInstrCost(
    unsigned Opcode, Type *Ty, TTI::TargetCostKind CostKind,
    TTI::OperandValueInfo Op1Info, TTI::OperandValueInfo Op2Info,
    ArrayRef<const Value *> Args, const Instruction *CxtI) const {
  auto Base = [&]() {
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Op1Info,
                                         Op2Info, Args, CxtI);
  };
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput)
    return Base();

  if (!Ty->isVectorTy()) {
    // Scalar costs the vector ones are compared with.
    if (Ty->isFloatTy()) {
      switch (Opcode) {
      case Instruction::FAdd:
      case Instruction::FSub:
      case Instruction::FMul:
        return 1; // add.s, mul.s 0.625
      case Instruction::FDiv:
        return 30; // div.s 15
      }
    } else if (Ty->isDoubleTy()) {
      switch (Opcode) {
      case Instruction::FAdd:
      case Instruction::FSub:
        return 2; // add.d 1.0
      case Instruction::FMul:
        return 4; // mul.d 2.0
      case Instruction::FDiv:
        return 56; // div.d 28
      }
    } else if (Ty->isIntegerTy() && Ty->getIntegerBitWidth() <= 32) {
      switch (Opcode) {
      case Instruction::Mul:
        return 2; // mul 1.0
      case Instruction::SDiv:
      case Instruction::UDiv:
      case Instruction::SRem:
      case Instruction::URem:
        if (!Op2Info.isConstant())
          return 20; // div + mflo: 9.8 cycles per element measured in a
                     // loop on the Q2 (the divider finishes early on small
                     // operands; 22 is its worst case)
        break;
      }
    }
    return Base();
  }

  InstructionCost Parts;
  MVT VT;
  if (!isMSAType(Ty, Parts, VT))
    return Base();
  unsigned Bits = VT.getScalarSizeInBits();
  unsigned Lanes = VT.getVectorNumElements();
  unsigned Cost;
  switch (Opcode) {
  case Instruction::Add:
  case Instruction::Sub:
    Cost = 1;
    break;
  case Instruction::Mul:
    Cost = Bits == 64 ? 8 : 1; // mulv.d 4.0
    break;
  case Instruction::SDiv:
  case Instruction::UDiv:
  case Instruction::SRem:
  case Instruction::URem:
    // Lane-serial: div_s.w takes 66 cycles, 16.5 per lane, whatever the
    // operands (17 cycles per element in a loop on the Q2, 1.74 times the
    // scalar loop). The other element sizes are not measured and take the
    // same per lane here. A
    // constant divisor is still divided by (ldi + div); only a signed power
    // of two becomes shifts (srai, srai, srli, addv).
    if (Opcode == Instruction::SDiv && Op2Info.isConstant() &&
        Op2Info.isPowerOf2())
      Cost = 7;
    else if (Opcode == Instruction::UDiv && Op2Info.isConstant() &&
             Op2Info.isPowerOf2())
      Cost = X2000Op2;
    else
      Cost = 33 * std::max(Lanes, 4u);
    break;
  case Instruction::And:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
    Cost = X2000Op2;
    break;
  case Instruction::FAdd:
  case Instruction::FSub:
    Cost = Bits == 64 ? 4 : 1; // fadd.d 2.0, fadd.w 0.625
    break;
  case Instruction::FMul:
    Cost = Bits == 64 ? 8 : 1; // fmul.d 4.0, fmul.w 0.625
    break;
  case Instruction::FDiv:
    // fdiv.d 56, fdiv.w 60: per lane what div.d and div.s take. On the Q2
    // the vector loop equals the scalar one (ratio 1.00), so the tie goes
    // to the smaller scalar code.
    Cost = Bits == 64 ? 120 : 128;
    break;
  case Instruction::FNeg:
    Cost = X2000Op2; // bnegi
    break;
  default:
    return Base(); // frem: a libm call per lane
  }
  return Parts * Cost + shortVectorPenalty(DL, Ty);
}

InstructionCost MipsTTIImpl::getCmpSelInstrCost(
    unsigned Opcode, Type *ValTy, Type *CondTy, CmpInst::Predicate VecPred,
    TTI::TargetCostKind CostKind, TTI::OperandValueInfo Op1Info,
    TTI::OperandValueInfo Op2Info, const Instruction *I) const {
  InstructionCost Parts;
  MVT VT;
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput ||
      !isMSAType(ValTy, Parts, VT))
    return BaseT::getCmpSelInstrCost(Opcode, ValTy, CondTy, VecPred, CostKind,
                                     Op1Info, Op2Info, I);
  unsigned Short = shortVectorPenalty(DL, ValTy);
  switch (Opcode) {
  case Instruction::ICmp:
    // ceq, clt, cle 0.5; "ne" is ceq then an inversion.
    return Parts * (VecPred == CmpInst::ICMP_NE ? 1 + X2000Op2 : 1) + Short;
  case Instruction::FCmp:
    return Parts * X2000Op2 + Short;
  case Instruction::Select:
    // bsel.v or bmnz.v. A scalar condition is first spread over the lanes.
    if (CondTy && !CondTy->isVectorTy())
      return Parts * X2000Op2 + X2000Cross + Short;
    return Parts * X2000Op2 + Short;
  }
  return BaseT::getCmpSelInstrCost(Opcode, ValTy, CondTy, VecPred, CostKind,
                                   Op1Info, Op2Info, I);
}

InstructionCost MipsTTIImpl::getCastInstrCost(unsigned Opcode, Type *Dst,
                                              Type *Src,
                                              TTI::CastContextHint CCH,
                                              TTI::TargetCostKind CostKind,
                                              const Instruction *I) const {
  auto Base = [&]() {
    return BaseT::getCastInstrCost(Opcode, Dst, Src, CCH, CostKind, I);
  };
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput)
    return Base();

  bool IntFP = Opcode == Instruction::SIToFP || Opcode == Instruction::UIToFP ||
               Opcode == Instruction::FPToSI || Opcode == Instruction::FPToUI;
  if (!Dst->isVectorTy() || !Src->isVectorTy()) {
    // lb, lbu, lh and lhu extend as they load.
    if ((Opcode == Instruction::SExt || Opcode == Instruction::ZExt) && I &&
        !Dst->isVectorTy() && Dst->getScalarSizeInBits() <= 32 &&
        isa<LoadInst>(I->getOperand(0)) && I->getOperand(0)->hasOneUse())
      return 0;
    // mtc1 + cvt, or trunc + mfc1: 1.0 cycle each.
    if (IntFP && !Dst->isVectorTy() && !Src->isVectorTy() &&
        Dst->getScalarSizeInBits() <= 64 && Src->getScalarSizeInBits() <= 32 &&
        (Dst->isFloatingPointTy() || Dst->getScalarSizeInBits() <= 32))
      return 2 * X2000Op2;
    return Base();
  }

  InstructionCost SrcParts, DstParts;
  MVT SrcVT, DstVT;
  if (!isMSAType(Src, SrcParts, SrcVT) || !isMSAType(Dst, DstParts, DstVT))
    return Base();
  unsigned SrcBits = Src->getScalarSizeInBits();
  unsigned DstBits = Dst->getScalarSizeInBits();
  unsigned Lanes = cast<FixedVectorType>(Dst)->getNumElements();
  // What each lane costs when the backend moves it through a GPR or FPR.
  InstructionCost Scalarized = Lanes * (2 * X2000Cross + X2000Op2);

  // An i32 loop converted to f64 through v2i64 lanes took 37.6 cycles per
  // 4 elements on the Q2, 1.14 times the scalar mtc1 + cvt.d.w loop and
  // about 12 cycles more than the .w costs predict. The difference is put
  // on the 64-bit sign extension and ffint_s.d.
  unsigned Wide = DstBits == 64 ? 4 * X2000Op2 : X2000Op2;

  // The core issues in order. An extension is two or three instructions that
  // each wait for the one before (move.v, vshf; ilvr, slli, srai), and
  // without the machine scheduler the backend emits them back to back: the
  // pipeline then waits out their latencies, 5 and 9 cycles, instead of
  // doing other work. Measured: an i16 dot product with 8 sign extensions
  // per iteration took 94 cycles where throughput predicts 28, and ran 1.35
  // times slower than scalar. With the machine scheduler (CPU x2000) the
  // chains are interleaved and the throughput costs apply.
  bool Chained = !ST->enableMachineScheduler();

  switch (Opcode) {
  case Instruction::ZExt:
    if (SrcBits == 1)
      return Base();
    // vshf with a zero vector, one per destination register, and the move
    // that keeps its control vector.
    return DstParts * (Chained ? 10 : X2000Op2 + 1);
  case Instruction::SExt:
    if (SrcBits == 1)
      return Base();
    if (Chained)
      // 94 cycles for 8 extensions and the rest of that loop: 12 each.
      return DstParts * (24 + (DstBits == 64 ? 3 * X2000Op2 : 0));
    // ilvr (or vshf), slli, srai per destination register; twice that into
    // 64-bit elements (see the i32 to f64 note above).
    return DstParts * (3 * X2000Op2 + (DstBits > 2 * SrcBits ? 1 : 0) +
                       (DstBits == 64 ? 3 * X2000Op2 : 0));
  case Instruction::Trunc:
    if (DstBits == 1)
      return Base();
    // pckev halves the element size: one per pair of source registers and
    // level, and one for a single source register.
    {
      InstructionCost Cost = 0;
      InstructionCost Regs = SrcParts;
      for (unsigned Bits = SrcBits; Bits > DstBits; Bits /= 2) {
        Regs = Regs > 1 ? (Regs + 1) / 2 : Regs;
        Cost += Regs * X2000Op2;
      }
      return Cost;
    }
  case Instruction::SIToFP:
  case Instruction::UIToFP:
  case Instruction::FPToSI:
  case Instruction::FPToUI:
    if (SrcBits == DstBits)
      return DstParts * X2000Op2; // ffint, ftrunc: 1.0 cycle
    if ((Opcode == Instruction::SIToFP || Opcode == Instruction::UIToFP) &&
        SrcBits < DstBits) {
      // Extended to the float's element size, then ffint_s.
      Type *IntTy = VectorType::getInteger(cast<VectorType>(Dst));
      return getCastInstrCost(Opcode == Instruction::SIToFP ? Instruction::SExt
                                                            : Instruction::ZExt,
                              IntTy, Src, CCH, CostKind, nullptr) +
             DstParts * Wide;
    }
    if (Opcode == Instruction::FPToSI && DstBits < SrcBits) {
      // ftrunc_s, then narrowed with pckev.
      Type *IntTy = VectorType::getInteger(cast<VectorType>(Src));
      return SrcParts * X2000Op2 +
             getCastInstrCost(Instruction::Trunc, Dst, IntTy, CCH, CostKind,
                              nullptr);
    }
    // lowering: scalarized through GPRs and FPRs.
    return Scalarized;
  case Instruction::FPExt:
  case Instruction::FPTrunc:
    // lowering: cvt.d.s or cvt.s.d per lane with splati and insve, where
    // fexupr/fexupl and fexdo exist.
    return Lanes * 3 * X2000Op2;
  }
  return Base();
}

InstructionCost
MipsTTIImpl::getVectorInstrCost(unsigned Opcode, Type *Val,
                                TTI::TargetCostKind CostKind, unsigned Index,
                                const Value *Op0, const Value *Op1,
                                TTI::VectorInstrContext VIC) const {
  InstructionCost Parts;
  MVT VT;
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput ||
      !isMSAType(Val, Parts, VT) ||
      (Opcode != Instruction::ExtractElement &&
       Opcode != Instruction::InsertElement))
    return BaseT::getVectorInstrCost(Opcode, Val, CostKind, Index, Op0, Op1,
                                     VIC);
  if (VT.isFloatingPoint()) {
    // $fN is the low lane of $wN. Other lanes move with splati or insve
    // (1.0 cycle). They are priced like a GPR move because float lanes are
    // mostly taken apart for libm calls (floor, round, pow, sin), and every
    // MSA register is caller-saved: the live vectors are stored and
    // reloaded around each call.
    if (Opcode == Instruction::ExtractElement)
      return Index == 0 ? 0 : X2000Cross;
    return X2000Cross;
  }
  // copy_s or insert; a 64-bit element is two GPRs.
  return (Opcode == Instruction::ExtractElement ? X2000Extract : X2000Cross) *
         (VT.getScalarSizeInBits() == 64 ? 2 : 1);
}

/// Mask is one MSA interleave or pack instruction of \p N-element vectors:
/// ilvr, ilvl, ilvev, ilvod, pckev or pckod, with either operand order or
/// one source.
static bool isMSAInterleaveOrPack(ArrayRef<int> Mask, unsigned N) {
  if (Mask.size() != N || N < 2)
    return false;
  auto Matches = [&](function_ref<int(unsigned)> Pattern) {
    // Operand order as written, swapped, or both operands the same vector.
    for (unsigned Variant = 0; Variant < 3; ++Variant) {
      bool OK = true;
      for (unsigned I = 0; I < N && OK; ++I) {
        if (Mask[I] < 0)
          continue;
        int P = Pattern(I);
        if (Variant == 1)
          P = P < (int)N ? P + N : P - N;
        else if (Variant == 2)
          P %= N;
        OK = Mask[I] == P;
      }
      if (OK)
        return true;
    }
    return false;
  };
  unsigned H = N / 2;
  return Matches([&](unsigned I) { return I / 2 + (I % 2) * N; }) ||       // ilvr
         Matches([&](unsigned I) { return H + I / 2 + (I % 2) * N; }) ||   // ilvl
         Matches([&](unsigned I) { return (I & ~1u) + (I % 2) * N; }) ||   // ilvev
         Matches([&](unsigned I) { return (I | 1u) + (I % 2) * N; }) ||    // ilvod
         Matches([&](unsigned I) { return 2 * I; }) ||                     // pckev
         Matches([&](unsigned I) { return 2 * I + 1; });                   // pckod
}

InstructionCost
MipsTTIImpl::getShuffleCost(TTI::ShuffleKind Kind, VectorType *DstTy,
                            VectorType *SrcTy, ArrayRef<int> Mask,
                            TTI::TargetCostKind CostKind, int Index,
                            VectorType *SubTp, ArrayRef<const Value *> Args,
                            const Instruction *CxtI) const {
  auto Base = [&]() {
    return BaseT::getShuffleCost(Kind, DstTy, SrcTy, Mask, CostKind, Index,
                                 SubTp, Args, CxtI);
  };
  InstructionCost Parts, DstParts;
  MVT VT, DstVT;
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput ||
      !isMSAType(SrcTy, Parts, VT) || !isMSAType(DstTy, DstParts, DstVT))
    return Base();
  Kind = improveShuffleKindFromMask(Kind, Mask, SrcTy, Index, SubTp);
  unsigned Lanes = VT.getVectorNumElements();
  bool OneReg = Parts == 1 && DstParts == 1 &&
                cast<FixedVectorType>(SrcTy)->getNumElements() == Lanes &&
                cast<FixedVectorType>(DstTy)->getNumElements() == Lanes;

  switch (Kind) {
  case TTI::SK_Broadcast:
    return DstParts * X2000Op2; // splati; fill from a GPR is an insert
  case TTI::SK_ExtractSubvector:
    // A whole register of a wider vector is free.
    if (SubTp && Index % (int)Lanes == 0 &&
        cast<FixedVectorType>(SubTp)->getNumElements() % Lanes == 0)
      return 0;
    return Base();
  case TTI::SK_InsertSubvector:
    if (SubTp && Index % (int)Lanes == 0 &&
        cast<FixedVectorType>(SubTp)->getNumElements() % Lanes == 0)
      return 0;
    return Base();
  case TTI::SK_Reverse:
  case TTI::SK_PermuteSingleSrc:
  case TTI::SK_Select:
  case TTI::SK_Transpose:
  case TTI::SK_Splice:
  case TTI::SK_PermuteTwoSrc: {
    if (VT.isFloatingPoint()) {
      // lowering: float shuffles are not matched to MSA shuffles; each
      // lane moves with splati and insve.
      return DstParts * (VT == MVT::v2f64 ? 3 : 7) * X2000Op2;
    }
    if (OneReg && !Mask.empty() && isMSAInterleaveOrPack(Mask, Lanes))
      return X2000Op2;
    if (OneReg && VT == MVT::v4i32 &&
        (Kind == TTI::SK_Reverse || Kind == TTI::SK_PermuteSingleSrc))
      return X2000Op2; // shf.w
    // vshf and the move that keeps its control vector.
    InstructionCost Cost = DstParts * (X2000Op2 + 1);
    // A permutation over several registers reads two of them per result.
    if (Parts > 1 && Kind != TTI::SK_Reverse && Kind != TTI::SK_Select)
      Cost *= 2;
    return Cost;
  }
  default:
    return Base();
  }
}

InstructionCost MipsTTIImpl::getMemoryOpCost(unsigned Opcode, Type *Src,
                                             Align Alignment,
                                             unsigned AddressSpace,
                                             TTI::TargetCostKind CostKind,
                                             TTI::OperandValueInfo OpInfo,
                                             const Instruction *I) const {
  auto Base = [&]() {
    return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace,
                                  CostKind, OpInfo, I);
  };
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput)
    return Base();
  if (!Src->isVectorTy()) {
    // lw, lbu, lwc1, ldc1 1.0 cycle; sw, sb, swc1, sdc1 1.0 to 2.0.
    if (Src->isFloatTy() || Src->isDoubleTy() || Src->isPointerTy() ||
        (Src->isIntegerTy() && Src->getIntegerBitWidth() <= 32))
      return X2000Op2;
    if (Src->isIntegerTy(64))
      return 2 * X2000Op2;
    return Base();
  }
  InstructionCost Parts;
  MVT VT;
  if (!isMSAType(Src, Parts, VT))
    return Base();
  auto *VTy = cast<FixedVectorType>(Src);
  uint64_t Bits = DL.getTypeStoreSizeInBits(VTy).getFixedValue();
  if (Bits < 128) {
    // lowering: less than a register is loaded word by word into a stack
    // slot that ld then reads (a store-to-load stall of about 10 cycles),
    // and stored with a copy_s and a sw per word.
    unsigned Words = (Bits + 31) / 32;
    if (Opcode == Instruction::Load)
      return Words * 2 * X2000Op2 + X2000Op2 + 20;
    return Words * (X2000Extract + X2000Op2);
  }
  // ld 1.0 cycle aligned, 1.5 at other addresses (2.0 across a cache
  // line); st 1.0 sequential, 3.1 across a line.
  return Parts * (Alignment >= Align(16) ? X2000Op2 : X2000Op2 + 1);
}

InstructionCost
MipsTTIImpl::getIntrinsicInstrCost(const IntrinsicCostAttributes &ICA,
                                   TTI::TargetCostKind CostKind) const {
  auto Base = [&]() { return BaseT::getIntrinsicInstrCost(ICA, CostKind); };
  // The MSA lowering marks FLOG2, FEXP2 and FMA legal for vectors in the
  // form its own intrinsics need: flog2 is the exponent (logb), fexp2 takes
  // an integer exponent, and fmadd is selected for fma(a, b, c) as
  // a + b * c. That serves mips.flog2, mips.fexp2 and mips.fmadd and is
  // wrong for llvm.log2, llvm.exp2 (also what pow(2, x) becomes) and
  // llvm.fma. Scalar code calls libm for all three; a vectorizer must
  // never widen them.
  if (useX2000Costs() && ICA.getReturnType()->isVectorTy() &&
      (ICA.getID() == Intrinsic::log2 || ICA.getID() == Intrinsic::exp2 ||
       ICA.getID() == Intrinsic::fma))
    return InstructionCost::getInvalid();
  if (!useX2000Costs() || CostKind != TTI::TCK_RecipThroughput)
    return Base();
  Type *RetTy = ICA.getReturnType();
  if (!RetTy->isVectorTy()) {
    switch (ICA.getID()) {
    case Intrinsic::sqrt:
      if (RetTy->isFloatTy())
        return 28; // sqrt.s 14
      if (RetTy->isDoubleTy())
        return 56; // sqrt.d 28
      break;
    case Intrinsic::fmuladd:
      // mul + add; madd.s is no faster (0.875 against 1.25).
      if (RetTy->isFloatTy())
        return 2;
      if (RetTy->isDoubleTy())
        return 6;
      break;
    default:
      break;
    }
    return Base();
  }
  InstructionCost Parts;
  MVT VT;
  if (!isMSAType(RetTy, Parts, VT))
    return Base();
  if (ICA.getID() == Intrinsic::fptosi_sat ||
      ICA.getID() == Intrinsic::fptoui_sat) {
    // ftrunc_s or ftrunc_u at the float's element size; a narrower result
    // is clamped (max_s, min_s) and narrowed with pckev.
    InstructionCost SrcParts;
    MVT SrcVT;
    if (ICA.getArgTypes().empty() ||
        !isMSAType(ICA.getArgTypes()[0], SrcParts, SrcVT))
      return Base();
    Type *SrcTy = ICA.getArgTypes()[0];
    unsigned SrcBits = SrcTy->getScalarSizeInBits();
    unsigned DstBits = RetTy->getScalarSizeInBits();
    if (DstBits == SrcBits)
      return SrcParts * X2000Op2;
    if (DstBits > SrcBits || DstBits < 8)
      return Base();
    Type *IntTy = VectorType::getInteger(cast<VectorType>(SrcTy));
    return SrcParts * (X2000Op2 + 2) +
           getCastInstrCost(Instruction::Trunc, RetTy, IntTy,
                            TTI::CastContextHint::None, CostKind, nullptr);
  }
  unsigned Bits = VT.getScalarSizeInBits();
  bool FP = VT.isFloatingPoint();
  unsigned Cost;
  switch (ICA.getID()) {
  case Intrinsic::smin:
  case Intrinsic::smax:
  case Intrinsic::umin:
  case Intrinsic::umax:
    Cost = 1; // min_s, max_s, min_u, max_u 0.5
    break;
  case Intrinsic::abs:
    Cost = 2; // subv from zero, max_s
    break;
  case Intrinsic::ctlz:
  case Intrinsic::ctpop:
    Cost = X2000Op2; // nlzc, pcnt: not measured, taken as 1.0
    break;
  case Intrinsic::cttz:
    Cost = 1 + 3 * X2000Op2; // subvi, xor, and, pcnt
    break;
  case Intrinsic::uadd_sat:
    Cost = X2000Op2 + 2; // xori, min_u, addv
    break;
  case Intrinsic::usub_sat:
    Cost = 2; // max_u, subv
    break;
  case Intrinsic::sadd_sat:
  case Intrinsic::ssub_sat:
    // lowering: addv, clt_s, clti_s, xor, srai, bnegi, bsel where adds_s
    // and subs_s exist.
    Cost = 3 + 4 * X2000Op2;
    break;
  case Intrinsic::fshl:
  case Intrinsic::fshr:
    Cost = 3 * X2000Op2 + 1; // shift, shift, or; subv for a variable amount
    break;
  case Intrinsic::bswap:
    if (Bits != 16)
      return Base();
    Cost = 3 * X2000Op2; // srli, slli, or
    break;
  case Intrinsic::fabs:
    if (!FP)
      return Base();
    Cost = X2000Op2; // bclri
    break;
  case Intrinsic::sqrt:
    if (!FP)
      return Base();
    Cost = 112; // fsqrt.w, fsqrt.d 56
    break;
  case Intrinsic::rint:
    if (!FP)
      return Base();
    Cost = X2000Op2; // frint
    break;
  case Intrinsic::fmuladd:
    if (!FP)
      return Base();
    Cost = Bits == 64 ? 12 : 2; // fmul + fadd
    break;
  case Intrinsic::copysign:
    if (!FP)
      return Base();
    Cost = Bits == 64 ? 4 * X2000Op2 : X2000Op2;
    break;
  default:
    // Rounding other than rint, minnum, maxnum and the saturating float
    // conversions are libm calls or scalar code per lane; the generic
    // scalarization cost applies.
    return Base();
  }
  return Parts * Cost + shortVectorPenalty(DL, RetTy);
}
