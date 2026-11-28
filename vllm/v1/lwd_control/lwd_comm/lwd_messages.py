# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Business messages of the LWD edge-cloud control plane.

Ported from the `prefill_only_chunked_prefill_mm` branch. Messages carry
scheduling metadata only; tensors travel on the data plane. The control link
treats them as opaque payloads.

The message decoder reads the shared fields before the connection's codec
decodes the required extra block. The codec supplies its own default block.
"""

import dataclasses
import json
import logging
from collections.abc import Callable
from operator import attrgetter
from typing import Any, Literal, TypeAlias, TypeVar, cast

import msgspec

from vllm.lwd_logger import lwd_logger

T = TypeVar("T")

LWD_MESSAGE_VERSION = 6

LWD_NOT_FINISHED = -1
"""`LwdC2eNotify.finish_reasons` value of a request still running."""


class LwdRangeItem(
    msgspec.Struct, gc=False, omit_defaults=True, forbid_unknown_fields=True
):
    """One request's prompt chunk inside a prefill batch."""

    request_id: str
    offset: int
    """Chunk start in the prompt; the cloud requires it to equal the number
    of tokens it has already computed for the request."""
    num_tokens: int
    is_refill: bool = False
    """Out-of-band embedding refill after cloud preemption."""
    prefix_nonce: int = 0
    """Generation of the request that owns this chunk."""
    extra: "bytes | LwdExtra" = b""
    """Business values during assembly, encoded bytes on the wire."""


class LwdRangeNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Announces the chunks of one prefill batch.

    Duplicates are idempotent per (request_id, offset).
    """

    seqno: int
    """Batch number pairing the batch with its data-plane transfer."""
    items: list[LwdRangeItem] = []
    extra: bytes = b""


class LwdRequestNotify(
    msgspec.Struct, gc=False, tag=True, omit_defaults=True, forbid_unknown_fields=True
):
    """Edge -> cloud. Registers a request before its prefill chunks.

    Sampling fields are the ones that change cloud-side token selection;
    detokenizer-level parameters such as stop strings stay on the edge.
    """

    request_id: str
    num_prompt_tokens: int
    max_tokens: int = 16
    block_hashes: list[bytes] = []
    """Full-block hash chain of the prompt for cloud prefix cache hits; empty
    makes the cloud hash locally."""
    prefix_nonce: int = 0
    """Nonzero while the edge waits for a matching LwdPrefixReadyNotify."""
    skip_reading_prefix_cache: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    seed: int | None = None
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    ignore_eos: bool = False
    stop_token_ids: list[int] = []
    min_tokens: int = 0
    eos_token_id: int | None = None
    """Resolved by the edge tokenizer; the cloud cannot derive it. None leaves
    `max_tokens` as the only stop condition on the cloud."""
    structured_outputs: str = ""
    """`lwd_encode_structured_outputs` wire JSON of the validated
    `StructuredOutputsParams`; empty for a plain request. The cloud rebuilds
    the params, compiles the grammar and applies the sampling bitmask; the
    edge compiles its own copy only for the picker's grammar-ready filter."""
    reasoning_ended: bool | None = None
    """Initial reasoning-ended state computed by the edge frontend; the cloud
    seeds its grammar gate from this instead of defaulting to thinking=True."""
    extra: bytes = b""


def lwd_encode_structured_outputs(params: Any) -> str:
    """JSON wire form of a validated `StructuredOutputsParams`.

    The private fields (`_backend*`, `init=False`) never ride the field
    dict: `params_cls(**fields)` rejects them as constructor keywords, so the
    edge-chosen backend travels next to the fields in the envelope and is
    re-attached after decode. This is the single implementation shared by the
    edge packer and the cloud rebuild.
    """
    data = dataclasses.asdict(params)
    backend = data.pop("_backend", None)
    data.pop("_backend_was_auto", None)
    return json.dumps({"fields": data, "backend": backend})


def lwd_decode_structured_outputs(payload: str, params_cls: type[T]) -> T | None:
    """Rebuild the constraint params from the wire JSON; None if plain.

    Args:
        payload: The `LwdRequestNotify.structured_outputs` string.
        params_cls: The dataclass to rebuild (its public, `init=True` fields
            must match the envelope's `fields` dict).

    Returns:
        The rebuilt params with `_backend` re-attached, or None when the
        payload is the plain-request empty string.

    Raises:
        ValueError: The payload is not a well-formed envelope.

    """
    if not payload:
        return None
    try:
        envelope = json.loads(payload)
        fields = envelope["fields"]
        backend = envelope["backend"]
        if not isinstance(fields, dict):
            raise TypeError(f"fields must be a dict, got {type(fields).__name__}")
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"malformed structured_outputs payload {payload!r}") from exc
    try:
        params = params_cls(**fields)
    except TypeError as exc:
        raise ValueError(
            f"structured_outputs fields do not fit {params_cls}: {exc}"
        ) from exc
    # init=False private field: cannot ride the constructor, reattach here.
    cast(Any, params)._backend = backend
    return params


def lwd_encode_reasoning_parser_kwargs(kwargs: dict[str, Any] | None) -> str:
    """Wire JSON of a request's `reasoning_parser_kwargs`; empty when absent."""
    return "" if kwargs is None else json.dumps(kwargs)


def lwd_decode_reasoning_parser_kwargs(payload: str) -> dict[str, Any] | None:
    """Rebuild `reasoning_parser_kwargs` from the wire JSON; None when absent."""
    return None if not payload else json.loads(payload)


LWD_SAMPLING_FIELDS: tuple[tuple[str, object], ...] = (
    ("max_tokens", 16),
    ("temperature", 1.0),
    ("top_p", 1.0),
    ("top_k", 0),
    ("min_p", 0.0),
    ("seed", None),
    ("repetition_penalty", 1.0),
    ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0),
    ("ignore_eos", False),
    ("stop_token_ids", []),
    ("min_tokens", 0),
)
"""(field, default) of the `SamplingParams` arguments `LwdRequestNotify`
carries; the edge packs and the cloud rebuilds them from this one table.
`eos_token_id` is not a `SamplingParams` argument and travels on its own."""
LWD_SAMPLING_DEFAULTS = dict(LWD_SAMPLING_FIELDS)


class LwdAbortNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Aborts a request."""

    request_id: str
    prefix_nonce: int = 0
    """Generation to abort; zero is the legacy form."""
    extra: bytes = b""


class LwdGenChainNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Full prompt+generated hash chain; replaces prior chains."""

    request_id: str
    block_hashes: list[bytes] = []
    block_size: int = 0
    extra: bytes = b""


class LwdFinishNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Edge -> cloud. Final full chain, usage counters and publish decision."""

    request_id: str
    prompt_tokens: int
    completion_tokens: int
    full_block_hashes: list[bytes] = []
    publish_cache: bool = True
    extra: bytes = b""


class LwdCloudParamsNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Scheduling limits both sides must agree on.

    A mismatch does not break the link: it makes the cloud hold prefills and
    serialize them behind decodes without any error, so the edge must check
    these against its own configuration before serving.
    """

    max_num_batched_tokens: int
    max_num_seqs: int
    num_speculative_tokens: int
    dp_coordinator_addr: str = ""
    """Frontend stats endpoint of this DP rank's coordinator, for the edge to
    trigger the first DP wave; empty when the cloud runs no coordinator
    (single DP or non-MoE engines)."""
    prefix_caching: bool = False
    hash_block_size: int = 0
    prefix_alignment_tokens: int = 0
    prefix_alignment_required: bool = False
    prefix_use_eagle: bool = False
    prefix_hash_block_size: int = 0
    extra: bytes = b""


class LwdPrefixReadyNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Result of one nonce-scoped prefix reservation."""

    request_id: str
    hit_tokens: int
    nonce: int
    error: str = ""
    replay_start: int = -1
    """First prompt row the edge must send for bounded replay; -1 when absent."""
    extra: bytes = b""


class LwdRefillNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Re-embed an absolute prompt range after preemption."""

    request_id: str
    start_row: int
    end_row: int
    prefix_nonce: int = 0
    """Request generation that requested this refill; zero is the legacy form."""
    extra: bytes = b""


class LwdC2eNotify(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Metadata of one cloud step.

    Arrives before the step's hidden states so the edge can post a receive of
    the exact size. `hidden_num_elements == 0` only finishes requests.
    """

    hidden_num_elements: int
    top_id_ths: list[list[int]]
    num_accepted_tokens: list[int]
    req_ids: list[str]
    finish_reasons: list[int] = []
    """Per request, aligned with `req_ids`: `LWD_NOT_FINISHED` or a
    `FinishReason` value."""
    down_seqno: int = -1
    """Channel sequence number of this step's DOWN hidden-state transfer; the
    edge pairs its receive with it."""
    token_ids: list[list[int]] = []
    """Diagnostics only: accepted token ids per request; empty unless the
    edge skips sampling."""
    prefix_nonces: list[int] = []
    """Generation of each request row, aligned with req_ids."""
    extra: bytes = b""


class LwdCloudHeartbeat(msgspec.Struct, gc=False, tag=True):  # type: ignore[call-arg]
    """Cloud -> edge. Liveness keepalive of one cloud DP rank.

    The edge keeps per-connection liveness accounts: no beat within the
    silent threshold (the edge engine's ``LWD_HELLO_SILENT_S``) is a
    silent verdict (the edge
    tears the data-plane
    links down and gates new requests until the next beat), and a
    ``boot_id`` change is a cloud restart verdict. The boot id is random
    per cloud process launch, i.e. the epoch of this DP rank."""

    boot_id: str
    extra: bytes = b""


LwdEdgeToCloudMessage: TypeAlias = (
    LwdRequestNotify
    | LwdRangeNotify
    | LwdAbortNotify
    | LwdGenChainNotify
    | LwdFinishNotify
)
LwdCloudToEdgeMessage: TypeAlias = (
    LwdCloudParamsNotify
    | LwdCloudHeartbeat
    | LwdC2eNotify
    | LwdPrefixReadyNotify
    | LwdRefillNotify
)
LwdMessage: TypeAlias = LwdEdgeToCloudMessage | LwdCloudToEdgeMessage


class LwdExtra(msgspec.Struct, gc=False):
    """Business values supplied to or returned by a version's extra codec."""

    has_mrope: bool = False
    image_placeholder_spans: list[int] = []
    mrope_positions: bytes = b""
    prefix_hit_tokens: int = 0
    reasoning_parser_kwargs: str = ""


_LWD_EDGE_TO_CLOUD_DECODER = msgspec.msgpack.Decoder(LwdEdgeToCloudMessage)
_LWD_CLOUD_TO_EDGE_DECODER = msgspec.msgpack.Decoder(LwdCloudToEdgeMessage)


class LwdExtraV5(
    msgspec.Struct, gc=False, omit_defaults=True, forbid_unknown_fields=True
):
    """Wire format for v5 extra fields."""

    has_mrope: bool = False
    """Whether the request that owns this range item uses M-RoPE."""
    image_placeholder_spans: list[int] = []
    """Flattened (start, length, token_id) runs that the cloud's image routing uses."""
    mrope_positions: bytes = b""
    """Contiguous int64 M-RoPE positions. Requests carry the full prompt as
    [3, num_prompt_tokens]; range items use this for legacy per-chunk positions.
    """
    prefix_hit_tokens: int = 0
    """Gateway probe boundary. Use its snapshot or fall back to zero if stale.
    Native nonce negotiation uses its own reservation.
    """
    reasoning_parser_kwargs: str = ""
    """JSON of the chat-template kwargs used by the cloud's reasoning parser."""


class LwdExtraV6(  # type: ignore[call-arg]
    msgspec.Struct, gc=False, omit_defaults=True, forbid_unknown_fields=True
):
    """Wire format for v6 extra fields."""

    mrope_position_axes: Literal[0, 3]
    """Axis count advertised by the range item, or zero without M-RoPE."""
    image_placeholder_spans: list[int] = []
    mrope_positions: bytes = b""
    prefix_hit_tokens: int = 0
    reasoning_parser_kwargs: str = ""


_LWD_V5_EXTRA_DECODER = msgspec.msgpack.Decoder(LwdExtraV5)
_LWD_V6_EXTRA_DECODER = msgspec.msgpack.Decoder(LwdExtraV6)
# Use the frozen wire field list when the business object gains new fields.
_lwd_v5_extra_values = attrgetter(*LwdExtraV5.__struct_fields__)


def _lwd_encode_v5_extra(extra: LwdExtra) -> bytes:
    return msgspec.msgpack.encode(LwdExtraV5(*_lwd_v5_extra_values(extra)))


def _lwd_decode_v5_extra(payload: bytes) -> LwdExtra:
    extra = _LWD_V5_EXTRA_DECODER.decode(payload)
    return _lwd_business_extra(extra, has_mrope=extra.has_mrope)


def _lwd_encode_v6_extra(extra: LwdExtra) -> bytes:
    return msgspec.msgpack.encode(
        LwdExtraV6(
            mrope_position_axes=3 if extra.has_mrope else 0,
            image_placeholder_spans=extra.image_placeholder_spans,
            mrope_positions=extra.mrope_positions,
            prefix_hit_tokens=extra.prefix_hit_tokens,
            reasoning_parser_kwargs=extra.reasoning_parser_kwargs,
        )
    )


def _lwd_decode_v6_extra(payload: bytes) -> LwdExtra:
    extra = _LWD_V6_EXTRA_DECODER.decode(payload)
    return _lwd_business_extra(extra, has_mrope=extra.mrope_position_axes == 3)


def _lwd_business_extra(extra: LwdExtraV5 | LwdExtraV6, *, has_mrope: bool) -> LwdExtra:
    return LwdExtra(
        has_mrope=has_mrope,
        image_placeholder_spans=extra.image_placeholder_spans,
        mrope_positions=extra.mrope_positions,
        prefix_hit_tokens=extra.prefix_hit_tokens,
        reasoning_parser_kwargs=extra.reasoning_parser_kwargs,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _LwdExtraCodec:
    encode: Callable[[LwdExtra], bytes]
    decode: Callable[[bytes], LwdExtra]
    empty: bytes


_LWD_EXTRA_CODECS = {
    5: _LwdExtraCodec(
        _lwd_encode_v5_extra, _lwd_decode_v5_extra, _lwd_encode_v5_extra(LwdExtra())
    ),
    6: _LwdExtraCodec(
        _lwd_encode_v6_extra, _lwd_decode_v6_extra, _lwd_encode_v6_extra(LwdExtra())
    ),
}


def lwd_supports_message_version(message_version: int) -> bool:
    return message_version in _LWD_EXTRA_CODECS


def _lwd_extra_codec(message_version: int) -> _LwdExtraCodec:
    codec = _LWD_EXTRA_CODECS.get(message_version)
    if codec is None:
        raise msgspec.ValidationError(
            f"Unsupported LWD message version {message_version}"
        )
    return codec


def _lwd_log_wire_extra(
    operation: str,
    message_version: int,
    message: LwdRequestNotify | LwdRangeItem,
    extra: bytes,
) -> None:
    # Inspect the encoded block so defaults omitted on the wire stay absent
    # in the trace. Log scalar routing values without dumping model payloads.
    try:
        fields = msgspec.msgpack.decode(extra, type=dict[str, object])
    except (msgspec.DecodeError, msgspec.ValidationError):
        return
    values = {
        name: value
        for name, value in fields.items()
        if name in ("has_mrope", "mrope_position_axes", "prefix_hit_tokens")
        and isinstance(value, int)
    }
    lwd_logger.debug(
        "[comm][wire] %s %s version=%d request_id=%r extra_fields=%s extra_values=%s",
        operation,
        type(message).__name__,
        message_version,
        message.request_id,
        sorted(fields),
        values,
    )


def lwd_encode_message(
    message: LwdMessage,
    *,
    message_version: int = LWD_MESSAGE_VERSION,
    extra: LwdExtra | None = None,
) -> bytes:
    """Encode a business message for the connection."""
    codec = _lwd_extra_codec(message_version)
    encode_extra, empty_extra = codec.encode, codec.empty
    wire_extra = (
        encode_extra(extra) if extra is not None else message.extra or empty_extra
    )
    if isinstance(message, LwdRangeNotify):
        trace_wire = lwd_logger.isEnabledFor(logging.DEBUG)
        items = []
        for item in message.items:
            fields = item.extra
            if isinstance(fields, LwdExtra):
                item_extra = encode_extra(fields)
            else:
                item_extra = fields or empty_extra
            if trace_wire:
                _lwd_log_wire_extra("edge encode", message_version, item, item_extra)
            items.append(msgspec.structs.replace(item, extra=item_extra))
        message = msgspec.structs.replace(message, extra=wire_extra, items=items)
    else:
        if isinstance(message, LwdRequestNotify) and lwd_logger.isEnabledFor(
            logging.DEBUG
        ):
            _lwd_log_wire_extra("edge encode", message_version, message, wire_extra)
        message = msgspec.structs.replace(message, extra=wire_extra)
    return msgspec.msgpack.encode(message)


def _lwd_require_extra(extra: bytes | LwdExtra) -> bytes:
    if not isinstance(extra, bytes):
        raise msgspec.ValidationError("LWD extra block must be bytes")
    if not extra:
        raise msgspec.ValidationError("Missing required LWD extra block")
    return extra


def lwd_decode_message_extra(message: LwdMessage, message_version: int) -> LwdExtra:
    codec = _lwd_extra_codec(message_version)
    wire_extra = _lwd_require_extra(message.extra)
    extra = codec.decode(wire_extra)
    if isinstance(message, LwdRangeNotify):
        trace_wire = lwd_logger.isEnabledFor(logging.DEBUG)
        for item in message.items:
            item_extra = _lwd_require_extra(item.extra)
            codec.decode(item_extra)
            if trace_wire:
                _lwd_log_wire_extra("cloud decode", message_version, item, item_extra)
    elif isinstance(message, LwdRequestNotify) and lwd_logger.isEnabledFor(
        logging.DEBUG
    ):
        _lwd_log_wire_extra("cloud decode", message_version, message, wire_extra)
    return extra


def lwd_decode_edge_to_cloud(data: bytes | memoryview) -> LwdEdgeToCloudMessage:
    """Decode a payload received by the cloud.

    Raises:
        msgspec.DecodeError: Not valid msgpack.
        msgspec.ValidationError: Not an edge -> cloud message.

    """
    return _LWD_EDGE_TO_CLOUD_DECODER.decode(data)


def lwd_decode_cloud_to_edge(data: bytes | memoryview) -> LwdCloudToEdgeMessage:
    """Decode a payload received by the edge.

    Raises:
        msgspec.DecodeError: Not valid msgpack.
        msgspec.ValidationError: Not a cloud -> edge message.

    """
    return _LWD_CLOUD_TO_EDGE_DECODER.decode(data)
