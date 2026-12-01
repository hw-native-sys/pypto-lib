# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Translate the admitted physical VPTO subset to same-TU A5 VF intrinsics.

PTOAS has already selected the masks, element offsets and conversion modes.
Reject operations and modes outside this subset before compiling the image.
"""

import re
from collections import Counter
from dataclasses import dataclass

_SSA = r"%[\w.$]+(?:#\d+)?"
_TYPE = {"bf16": "bfloat16_t", "f32": "float", "i32": "int32_t", "si32": "int32_t"}
_BYTES = {"bf16": 2, "f32": 4, "i32": 4, "si32": 4}
_POINTER = rf"({_SSA}): !pto.ptr<({'|'.join(_TYPE)}), ub>"
_MEMORY = rf"({_SSA})\[({_SSA})\]"
_CTYPE = r"(?:index|i16|i32|f32)"
_LITERAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ATTR = re.compile(r'([a-z_]+) = "([A-Za-z0-9_]+)"')
_REG = re.compile(r"!pto\.vreg<\d+x(\w+)>")
_ASSIGN = re.compile(rf"^({_SSA}) = (.+)$")
_LOOP = re.compile(
    rf"(?:(?P<result>{_SSA})(?::(?P<count>\d+))? = )?"
    rf"scf\.for (?P<counter>{_SSA}) = (?P<start>{_SSA}) to (?P<end>{_SSA}) step (?P<step>{_SSA})"
    r"(?: iter_args\((?P<iter>[^)]+)\) -> \((?P<types>[^)]+)\))?(?:\s*: i16)? \{"
)
_MATH = {"vadd": 3, "vmul": 3, "vmuls": 3, "vadds": 3, "vexp": 2, "vsqrt": 2, "vdiv": 3}


@dataclass
class _Binding:
    cpp: str
    integer: int | None = None
    mask: str | None = None
    base: bool = False


class _VF:
    def __init__(self, lines: list[str], rebind: tuple[int, ...]) -> None:
        self.lines = lines
        self.uses = Counter(re.findall(_SSA, "\n".join(lines)))
        self.bindings: dict[str, _Binding] = {}
        self.output: list[str] = []
        self.scope = False
        self.carry: list[str] | None = None
        self.yielded = False
        self.closed_scope = False
        self.pending_pointers = set(rebind)
        self.pointers: dict[int, str] = {}

    def get(self, token: str) -> _Binding:
        if token not in self.bindings:
            raise ValueError(f"Unsupported unbound direct-resident VPTO value {token}")
        return self.bindings[token]

    def cpp(self, token: str) -> str:
        return self.get(token).cpp

    def line(self, statement: str) -> None:
        indent = 4 * (1 + self.scope + (self.carry is not None))
        self.output.append(" " * indent + statement)

    def bind(self, token: str, *, mask: str | None = None) -> str:
        name = f"v{len(self.bindings)}"
        self.bindings[token] = _Binding(name, mask=mask)
        return name

    def stencil(self, token: str, operation: str, args: list[str], types: str, *, initial: str = "") -> None:
        result = types.rsplit("->", maxsplit=1)[-1].strip()
        m = _REG.fullmatch(result)
        if not m or m[1] not in _TYPE:
            raise ValueError(f"Unsupported result type in direct-resident VPTO {operation}: {result}")
        name = self.bind(token)
        initializer = f" = {initial}" if initial else ""
        self.line(f"RegTensor<{_TYPE[m[1]]}> {name}{initializer};")
        self.line(f"{operation}({', '.join((name, *args))});")

    def loop(self, match: re.Match[str]) -> None:
        result, count, counter, start, end, step, carried, types = match.groups()
        if self.carry is not None or not self.scope or self.get(start).integer != 0 or self.get(step).integer != 1:
            raise ValueError("Direct-resident VPTO requires a canonical i16 register loop")
        bound = self.get(end)
        if bound.integer is not None and not 0 < bound.integer < 32768:
            raise ValueError("Direct-resident VPTO loop bound must be positive signed i16")
        carries = (carried or "").split(", ") if carried else []
        registers = (types or "").split(", ") if types else []
        if len(carries) != len(registers) or len(carries) != (int(count or "1") if result else 0):
            raise ValueError("Invalid direct-resident VPTO loop carriers")
        merged_names = []
        for lane, (carry, reg_type) in enumerate(zip(carries, registers)):
            entry = re.fullmatch(rf"({_SSA}) = ({_SSA})", carry)
            reg = _REG.fullmatch(reg_type)
            if not entry or not reg or reg[1] not in _TYPE:
                raise ValueError("Unsupported direct-resident VPTO loop carrier")
            merged = self.bind(f"{result}#{lane}" if count else result)
            self.line(f"RegTensor<{_TYPE[reg[1]]}> {merged} = {self.cpp(entry[2])};")
            self.bindings[entry[1]] = _Binding(merged)
            merged_names.append(merged)
        index = self.bind(counter)
        self.line(f"for (uint16_t {index} = 0; {index} < {bound.cpp}; ++{index}) {{")
        self.carry = merged_names
        self.yielded = False

    def scalar(self, target: str, code: str) -> bool:
        if m := re.fullmatch(rf"arith\.constant ({_LITERAL}) : ({_CTYPE})", code):
            value = float(m[1]) if m[2] == "f32" else int(m[1])
            cpp = f"{value:.9e}f" if isinstance(value, float) else str(value)
            self.bindings[target] = _Binding(cpp, value if isinstance(value, int) else None)
        elif code == "arith.constant 0xFF800000 : f32":
            self.bindings[target] = _Binding("(-__builtin_inff())")
        elif m := re.fullmatch(rf"arith\.index_cast ({_SSA}) : i16 to index", code):
            self.bindings[target] = self.get(m[1])
        elif m := re.fullmatch(rf"arith\.index_cast ({_SSA}) : index to i16", code):
            self.bindings[target] = _Binding(f"static_cast<uint16_t>({self.cpp(m[1])})")
        elif m := re.fullmatch(rf"arith\.(muli|addi) ({_SSA}), ({_SSA}) : index", code):
            op = "*" if m[1] == "muli" else "+"
            self.bindings[target] = _Binding(f"({self.cpp(m[2])} {op} {self.cpp(m[3])})")
        elif m := re.fullmatch(rf"builtin\.unrealized_conversion_cast ({_SSA}) : i32 to si32", code):
            self.bindings[target] = self.get(m[1])
        elif m := re.fullmatch(rf"pto\.castptr ({_SSA}) : !pto.ptr<\w+, ub> -> !pto.ptr<(\w+), ub>", code):
            if m[2] not in _TYPE:
                raise ValueError(f"Unsupported direct-resident UB cast {m[2]}")
            src = self.get(m[1])
            self.bindings[target] = _Binding(
                f"reinterpret_cast<__ubuf__ {_TYPE[m[2]]}*>({src.cpp})", base=src.base,
            )
        elif m := re.fullmatch(rf"pto\.addptr ({_SSA}), ({_SSA}) : <(\w+), ub>, index -> <\3, ub>", code):
            base, offset = self.get(m[1]), self.get(m[2])
            displacement = offset.integer * _BYTES[m[3]] if base.base and offset.integer is not None else None
            if displacement in self.pending_pointers:
                name = f"ub_{displacement}"
                self.pointers[displacement] = f"__ubuf__ {_TYPE[m[3]]}* {name}"
                self.pending_pointers.remove(displacement)
                self.bindings[target] = _Binding(name)
            else:
                self.bindings[target] = _Binding(f"({base.cpp} + {offset.cpp})")
        else:
            return False
        return True

    def vector(self, target: str, code: str, line_number: int) -> bool:
        instruction, sep, types = code.partition(" : ")
        if not sep or not self.scope:
            return False
        op, _, operands = instruction.removeprefix("pto.").partition(" ")
        operands, _, attr_text = operands.partition(" {")
        attrs = dict(_ATTR.findall(attr_text))
        attr = r'[a-z_]+ = "[A-Za-z0-9_]+"'
        if attr_text and not re.fullmatch(rf'{attr}(?:, {attr})*}}', attr_text):
            return False
        regs = re.findall(_SSA, operands)
        args = [self.cpp(token) for token in regs]
        if op in ("pset_b16", "pset_b32") and not attrs:
            m = re.fullmatch(r'"(PAT_ALL|PAT_VL(?:1|8|16|32|64))"', operands)
            if not m:
                return False
            name = self.bind(target, mask=m[1])
            self.line(f"MaskReg {name} = {op}({m[1]});")
        elif op == "vlds" and re.fullmatch(_MEMORY, operands) and attrs in (
            {}, {"dist": "UNPK_B16"}, {"dist": "BRC_B32"}
        ):
            self.stencil(target, op, [*args, attrs.get("dist", "NORM")], types)
        elif (
            op == "vcvt"
            and len(args) == 2
            and attrs == {"part": "EVEN"}
            and ("!pto.vreg<128xbf16>" in types and types.endswith("-> !pto.vreg<64xf32>"))
        ):
            self.stencil(target, op, [*args, "PART_EVEN"], types)
        elif (
            op == "vcvt"
            and len(args) == 2
            and attrs == {"part": "EVEN", "rnd": "R", "sat": "NOSAT"}
            and types.startswith("!pto.vreg<64xf32>")
            and types.endswith("-> !pto.vreg<128xbf16>")
        ):
            self.stencil(target, op, [*args, "ROUND_R", "RS_DISABLE", "PART_EVEN"], types)
        elif op in _MATH and not attrs and len(args) == _MATH[op]:
            self.stencil(target, op, [*args, "MODE_ZEROING"], types)
        elif op == "vmula" and not attrs and len(args) == 4:
            self.stencil(target, "vmula", [*args[1:], "MODE_ZEROING"], types, initial=args[0])
        elif op == "vcadd" and not attrs and len(args) == 2:
            self.stencil(target, op, [*args, "MODE_ZEROING"], types)
        elif op in ("vcmax", "vcmin") and not attrs and len(args) == 2:
            self.stencil(target, op, args, types)
        elif op == "vci" and attrs == {"order": "ASC"} and len(args) == 1 and types.endswith("!pto.vreg<64xsi32>"):
            self.stencil(target, op, [*args, "INC_ORDER"], types)
        elif op == "vcmp" and not attrs and len(args) == 3:
            predicate = operands.rsplit(", ", 1)[-1]
            if predicate not in ('"eq"', '"gt"', '"lt"'):
                return False
            name = self.bind(target)
            # VPTO materializes a partial compare predicate as a full compare
            # followed by a PAND. CCEC accepts that predicate on the compare.
            if line_number + 1 < len(self.lines) and self.uses[target] == 2:
                masked = re.fullmatch(
                    rf"({_SSA}) = pto\.pand {re.escape(target)}, ({_SSA}), {re.escape(regs[2])} : .+",
                    self.lines[line_number + 1],
                )
                if masked and self.get(regs[2]).mask == "PAT_ALL":
                    args[2] = self.cpp(masked[2])
                    self.bindings[masked[1]] = self.get(target)
            self.line(f"MaskReg {name};")
            self.line(f'vcmp_{predicate[1:-1]}({", ".join((name, *args))});')
        elif op == "pand" and not attrs and len(args) == 3:
            if target not in self.bindings:
                name = self.bind(target)
                self.line(f"MaskReg {name};")
                self.line(f"pand({', '.join((name, *args))});")
        elif op == "vsel" and not attrs and len(args) == 3:
            self.stencil(target, op, args, types)
        elif op == "vdup" and len(args) == 2:
            return self.duplicate(target, regs, attrs, types, line_number)
        else:
            return False
        return True

    def duplicate(
        self, target: str, regs: list[str], attrs: dict[str, str], types: str, line_number: int
    ) -> bool:
        if attrs == {"position": "LOWEST"}:
            if self._only_first_lane(target, line_number):
                self.bindings[target] = self.get(regs[0])
            else:
                self.stencil(target, "vdup", [*map(self.cpp, regs), "POS_LOWEST", "MODE_ZEROING"], types)
        elif not attrs and self.get(regs[1]).mask == "PAT_ALL" and types.startswith(("f32,", "si32,")):
            self.stencil(target, "vbr", [self.cpp(regs[0])], types)
        else:
            return False
        return True

    def _only_first_lane(self, target: str, line_number: int) -> bool:
        # VCADD puts its scalar in lane zero. Broadcast is immaterial when
        # the only consumer takes lane zero and gets all other lanes elsewhere.
        if self.uses[target] != 2:
            return False
        for line in self.lines[line_number + 1 :]:
            m = re.match(rf"{_SSA} = pto\.vsel ({_SSA}), ({_SSA}), ({_SSA}) :", line)
            if m and m[1] == target:
                return self.get(m[3]).mask == "PAT_VL1"
        return False

    def statement(self, text: str, line_number: int) -> None:
        if m := _LOOP.fullmatch(text):
            self.loop(m)
        elif text.startswith("scf.yield "):
            values = re.findall(_SSA, text)
            if self.carry is None or self.yielded or len(values) != len(self.carry):
                raise ValueError("Unexpected yield in direct-resident VPTO")
            for index, value in enumerate(values):
                self.line(f"auto tail{index} = {self.cpp(value)};")
            for index, carry in enumerate(self.carry):
                self.line(f"{carry} = tail{index};")
            self.yielded = True
        elif m := re.fullmatch(rf'pto\.vsts ({_SSA}), {_MEMORY}, ({_SSA})(?: \{{dist = "(1PT_B32|PK_B32)"\}})? : .+', text):
            if not self.scope:
                raise ValueError(f"Unsupported direct-resident VPTO store: {text}")
            value, pointer, offset, mask = map(self.cpp, m.groups()[:4])
            dist = {None: "NORM_B32", "1PT_B32": "ONEPT_B32", "PK_B32": "PK_B32"}[m[5]]
            self.line(f"vsts({value}, {pointer}, {offset}, {dist}, {mask});")
        elif m := re.fullmatch(r'pto.mem_bar "(VST_VLD|VLD_VST|VV_ALL)"', text):
            self.line(f"mem_bar({m[1]});")
        elif m := _ASSIGN.fullmatch(text):
            if not self.scalar(*m.groups()) and not self.vector(*m.groups(), line_number):
                raise ValueError(f"Unsupported direct-resident VPTO instruction: {text}")
        else:
            raise ValueError(f"Unsupported direct-resident VPTO statement: {text}")


def emit_vf_cpp(vpto: str, symbol: str, *, linkage: str = "", rebind: tuple[int, ...] = ()) -> str:
    """Render one non-post-updating, single-base UB helper as a typed A5 function."""
    lines = [line.strip() for line in vpto.splitlines() if line.strip()]
    scalar = rf"({_SSA}): (f32|index|i32)"
    signature = re.compile(
        rf"func\.func @\w+\({_POINTER}((?:, {_SSA}: (?:f32|index|i32))*)\) attributes \{{pto\.aiv\}} \{{"
    )
    entries = [idx for idx, line in enumerate(lines) if line.startswith("func.func")]
    if len(entries) != 1 or not (m := signature.fullmatch(lines[entries[0]])):
        raise ValueError("Direct-resident VPTO requires one AIV helper with one typed UB base")
    body = _VF(lines, rebind)
    body.bindings[m[1]] = _Binding("base", base=True)
    scalars = []
    for parameter in re.finditer(scalar, m[3]):
        name = f"scalar{len(scalars)}"
        body.bindings[parameter[1]] = _Binding(name)
        kind = {"f32": "float", "index": "int", "i32": "int32_t"}[parameter[2]]
        scalars.append(f"{kind} {name}")
    for idx, text in enumerate(lines[entries[0] + 1 :], entries[0] + 1):
        if text == "pto.vecscope {" and not body.scope and not body.closed_scope:
            body.line("__VEC_SCOPE__ {")
            body.scope = True
        elif text == "}" and body.carry is not None and (body.yielded or not body.carry):
            body.carry = None
            body.line("}")
        elif text == "}" and body.scope and body.carry is None:
            body.scope = False
            body.closed_scope = True
            body.line("}")
        elif text == "return" and body.closed_scope:
            break
        else:
            body.statement(text, idx)
    else:
        raise ValueError("Missing direct-resident VPTO helper terminator")
    if body.pending_pointers:
        raise ValueError(f"Missing direct-resident UB captures {sorted(body.pending_pointers)}")
    params = [f"__ubuf__ {_TYPE[m[2]]}* base", *(body.pointers[offset] for offset in rebind), *scalars]
    return f"{linkage}__tf__ __aicore__ void {symbol}({', '.join(params)})\n{{\n" + (
        "\n".join(body.output) + "\n}\n"
    )
