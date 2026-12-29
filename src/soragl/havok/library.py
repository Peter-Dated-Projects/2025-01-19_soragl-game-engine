"""Havok's WebAssembly build, called from Python.

Babylon.js publishes it for browsers (`HavokPhysics.wasm`, from version 1.3.14 of the npm
package `@babylonjs/havok`, MIT). As it starts, it describes its functions, structs and
enums to JavaScript. `Library` listens to that, so everything in the package's
`HavokPhysics.d.ts` can be called, and a newer .wasm brings its own additions:

    havok = library.load()
    body = havok.HP_Body_Create()
    havok.HP_Body_SetPosition(body, (0, 5, 0))
    havok.HP_Body_SetMotionType(body, havok.MotionType.DYNAMIC)

Structs are (nested) tuples and ids are ints. The `Result` that functions start their
answer with is checked, and left out.
"""

import enum
import functools
import struct
import time
from pathlib import Path

import wasmtime

WASM = Path(__file__).with_name("HavokPhysics.wasm")
PAGE = 65536  # bytes: WebAssembly memory grows by these
MOST_MEMORY = 2**31 - PAGE
SCRATCH = 4096  # bytes: room for the structs of one call
NUMBERS = {
    "bool": "?",
    "int": "i",
    "float": "f",
    "double": "d",
    "unsigned int": "I",
    "unsigned long": "I",
    "uint64_t": "Q",
}


class HavokError(Exception):
    """Havok refused a call: a released id, or an argument that makes no sense."""


class _Struct:
    """Reads and writes one struct as nested tuples. One with a single field (an id) is
    just that field."""

    def __init__(self, fields):  # [(offset, struct format or _Struct)]
        self.fields = fields
        self.leaves = []
        for at, kind in fields:
            inner = kind.leaves if isinstance(kind, _Struct) else [(0, kind)]
            self.leaves += [(at + offset, code) for offset, code in inner]
        layout, end = "<", 0
        for at, code in self.leaves:
            layout += f"{at - end}x{code}"
            end = at + struct.calcsize("<" + code)
        self.packer = struct.Struct(layout)

    def pack(self, value) -> bytes:
        return self.packer.pack(*self._flat(value))

    def _flat(self, value):
        value = (value,) if len(self.fields) == 1 else tuple(value)
        if len(value) != len(self.fields):
            raise ValueError(f"expected {len(self.fields)} values, not {value}")
        for (_, kind), part in zip(self.fields, value):
            if isinstance(kind, _Struct):
                yield from kind._flat(part)
            else:
                yield part

    def unpack(self, data):
        return self._nest(iter(self.packer.unpack(data)))

    def _nest(self, flat):
        value = tuple(
            kind._nest(flat) if isinstance(kind, _Struct) else next(flat)
            for _, kind in self.fields
        )
        return value[0] if len(value) == 1 else value


class Library:
    def __init__(self, path=WASM):
        engine = wasmtime.Engine()
        self._store = wasmtime.Store(engine)
        module = wasmtime.Module.from_file(engine, path)
        described = []  # what Havok says about itself
        imports = [
            wasmtime.Func(self._store, i.type, self._import(i.name, i.type, described))
            for i in module.imports
        ]
        exports = wasmtime.Instance(self._store, module, imports).exports(self._store)
        self._memory = exports["memory"]
        self._functions = exports["__indirect_function_table"]
        self._malloc, self._free = exports["malloc"], exports["free"]
        exports["__wasm_call_ctors"](self._store)
        exports["main"](self._store, 0, 0)
        self._scratch = self._malloc(self._store, SCRATCH)
        self._bind(described)

    def _import(self, name, kind, described):
        """What a browser would have given Havok under this name."""
        if name.startswith("_embind_"):
            return lambda *args: described.append((name.removeprefix("_embind_"), args))
        if name == "emscripten_get_heap_max":
            return lambda: MOST_MEMORY
        if name == "emscripten_resize_heap":
            return self._grow
        if name == "emscripten_get_now":
            return lambda: time.perf_counter() * 1000
        if name == "_abort_js":
            return self._abort
        # the rest is for printing and for calling back into JavaScript
        nothing = [0.0 if str(r).startswith("f") else 0 for r in kind.results]
        return lambda *args: nothing[0] if nothing else None

    def _grow(self, wanted) -> int:
        have = self._memory.data_len(self._store)
        wanted = min(max(wanted, have * 5 // 4), MOST_MEMORY)
        self._memory.grow(self._store, -((have - wanted) // PAGE))
        return 1

    def _abort(self):
        raise HavokError(
            "Havok gave up: it's out of memory, or was used after an error"
        )

    # ------------------------------------------------------------------------ #
    # memory
    # ------------------------------------------------------------------------ #

    def read(self, at: int, size: int) -> bytearray:
        return self._memory.read(self._store, at, at + size)

    def upload(self, data: bytes) -> int:
        """Copy `data` into Havok's memory, for functions that take an address. `free` it."""
        at = self._malloc(self._store, max(1, len(data)))
        self._memory.write(self._store, data, at)
        return at

    def free(self, at: int) -> None:
        self._free(self._store, at)

    # ------------------------------------------------------------------------ #
    # functions
    # ------------------------------------------------------------------------ #

    def _text(self, at) -> str:
        text = bytearray()
        while byte := self.read(at + len(text), 1)[0]:
            text.append(byte)
        return text.decode()

    def _words(self, at, count=1):
        return struct.unpack(f"<{count}I", self.read(at, 4 * count))

    def _bind(self, described) -> None:
        names, fields, enums, functions = {}, {}, {}, []
        for what, args in described:
            if what == "register_value_array":
                names[args[0]], fields[args[0]] = self._text(args[1]), []
            elif what == "register_value_array_element":
                offset = self._words(args[4])[0]
                fields[args[0]].append((offset, args[1]))
            elif what == "register_enum":
                names[args[0]], enums[args[0]] = self._text(args[1]), {}
            elif what == "register_enum_value":
                enums[args[0]][self._text(args[1])] = args[2]
            elif what == "register_function":
                functions.append(args)
            elif what in ("register_integer", "register_float", "register_bool"):
                names[args[0]] = self._text(args[1])
            elif what == "register_bigint":
                names[args[0]] = self._text(args[1])

        @functools.cache
        def kind(type_id):
            if type_id in fields:
                return _Struct([(at, kind(inner)) for at, inner in fields[type_id]])
            return "i" if type_id in enums else NUMBERS.get(names.get(type_id))

        for type_id, members in enums.items():
            setattr(self, names[type_id], enum.IntEnum(names[type_id], members))
        for name, count, types, _signature, _invoker, function, *_ in functions:
            name = self._text(name)
            if name.startswith("HP_"):
                answer, *takes = self._words(types, count)
                parts = [t for _, t in fields.get(answer, ())] or [answer]
                checked = names.get(parts[0]) == "Result"
                call = self._functions.get(self._store, function)
                setattr(
                    self,
                    name,
                    self._caller(
                        name, call, kind(answer), [kind(t) for t in takes], checked
                    ),
                )

    def _caller(self, name, function, answer, takes, checked):
        store, memory, scratch = self._store, self._memory, self._scratch
        big_answer = isinstance(answer, _Struct)
        # a struct of one number travels as that number; others by address
        by_address = [isinstance(t, _Struct) and len(t.leaves) > 1 for t in takes]

        def call(*args):
            if len(args) != len(takes):
                raise TypeError(f"{name} takes {len(takes)} arguments, not {len(args)}")
            at = scratch
            wire = []
            if big_answer:
                wire.append(at)
                at += -(-answer.packer.size // 8) * 8
            for value, take, address in zip(args, takes, by_address):
                if address:
                    data = take.pack(value)
                    memory.write(store, data, at)
                    wire.append(at)
                    at += -(-len(data) // 8) * 8
                else:
                    wire.append(float(value) if take in ("f", "d") else value)
            result = function(store, *wire)
            if big_answer:
                size = answer.packer.size
                result = answer.unpack(memory.read(store, scratch, scratch + size))
            if not checked:
                return result
            code, *rest = result if big_answer else (result,)
            if code:
                raise HavokError(f"{name}{args}: {self.Result(code).name}")
            return rest[0] if len(rest) == 1 else tuple(rest) or None

        call.__name__ = name
        return call


@functools.cache
def load() -> Library:
    """The one copy of Havok this program uses. The first call takes about 0.3 s."""
    return Library()
