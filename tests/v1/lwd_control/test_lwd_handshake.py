# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Link handshake: message and runner-version mismatches must fail closed."""

import msgspec
import pytest

from vllm.v1.lwd_control.lwd_comm.lwd_handshake import (
    LwdCloudHandshake,
    LwdEdgeHandshake,
    LwdHandshakeError,
)
from vllm.v1.lwd_control.lwd_comm.lwd_link_protocol import (
    LWD_LINK_PROTOCOL_VERSION,
    LwdLinkAccept,
    LwdLinkHello,
    LwdLinkReject,
    lwd_edge_identity,
)
from vllm.v1.lwd_control.lwd_comm.lwd_messages import (
    LWD_MESSAGE_VERSION,
    LwdAbortNotify,
    LwdCloudHeartbeat,
    LwdExtra,
    LwdPrefixReadyNotify,
    lwd_decode_cloud_to_edge,
    lwd_decode_edge_to_cloud,
    lwd_decode_message_extra,
    lwd_encode_message,
)


def _hello(
    message_version: int = LWD_MESSAGE_VERSION, runner_kind: str = "v1"
) -> LwdLinkHello:
    return LwdLinkHello(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        message_version=message_version,
        instance_id=3,
        dp_rank=0,
        dp_size=1,
        session_id="session-a",
        runner_kind=runner_kind,
    )


def test_handshake_accepts_current_message_version():
    cloud = LwdCloudHandshake(instance_id=2, dp_rank=0, dp_size=1)
    identity = lwd_edge_identity(3, 0, "session-a")
    decision = cloud.on_hello(identity, _hello())

    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.registered is not None
    assert cloud.message_version_of(decision.registered) == LWD_MESSAGE_VERSION

    repeated = cloud.on_hello(identity, _hello())
    assert isinstance(repeated.reply, LwdLinkAccept)
    assert repeated.registered is None
    assert cloud.message_version_of(decision.registered) == LWD_MESSAGE_VERSION

    assert cloud.drop_peer(decision.registered) == identity
    assert cloud.message_version_of(decision.registered) is None


def test_handshake_rejects_stale_message_version():
    cloud = LwdCloudHandshake(instance_id=2, dp_rank=0, dp_size=1)
    decision = cloud.on_hello(lwd_edge_identity(3, 0, "session-a"), _hello(4))

    assert isinstance(decision.reply, LwdLinkReject)
    assert "message version" in decision.reply.reason
    assert decision.registered is None


def test_cloud_v6_uses_each_edge_version_for_both_directions() -> None:
    cloud = LwdCloudHandshake(
        instance_id=2, dp_rank=0, dp_size=1, expected_edge_ids=(5,)
    )
    cases: tuple[tuple[int, dict[str, str]], ...] = (
        (5, {}),
        (6, {"compat_test_probe": "v6-extra"}),
    )
    peers = {}
    for version, _ in cases:
        cloud.allow_edge(version)
        hello = msgspec.structs.replace(_hello(version), instance_id=version)
        edge = LwdEdgeHandshake(hello, hello_retry_interval_s=1.0)
        identity = lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id)
        decision = cloud.on_hello(identity, hello)
        edge.on_reply(decision.reply)
        assert decision.registered is not None
        peers[version] = decision.registered

    for version, expected_extra in cases:
        cloud_version = cloud.message_version_of(peers[version])
        assert cloud_version == version
        request = lwd_decode_edge_to_cloud(
            lwd_encode_message(LwdAbortNotify("r1"), message_version=version)
        )
        assert msgspec.msgpack.decode(request.extra) == expected_extra
        assert lwd_decode_message_extra(request, cloud_version) == LwdExtra()

        other_version = 6 if version == 5 else 5
        for message in (LwdPrefixReadyNotify("r1", 8, 1), LwdCloudHeartbeat("boot-1")):
            response = lwd_decode_cloud_to_edge(
                lwd_encode_message(message, message_version=cloud_version)
            )
            assert msgspec.msgpack.decode(response.extra) == expected_extra
            assert lwd_decode_message_extra(response, version) == LwdExtra()
            with pytest.raises(msgspec.ValidationError):
                lwd_decode_message_extra(response, other_version)


def test_handshake_rejects_newer_message_version():
    cloud = LwdCloudHandshake(instance_id=2, dp_rank=0, dp_size=1)
    decision = cloud.on_hello(
        lwd_edge_identity(3, 0, "session-a"), _hello(LWD_MESSAGE_VERSION + 1)
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert "message version" in decision.reply.reason


def test_cloud_handshake_accepts_matching_runner_kind() -> None:
    handshake = LwdCloudHandshake(7, 0, 1, runner_kind="v2")
    hello = _hello(runner_kind="v2")

    decision = handshake.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id),
        hello,
    )

    assert isinstance(decision.reply, LwdLinkAccept)
    assert decision.reply.runner_kind == "v2"
    assert decision.registered is not None


def test_cloud_handshake_rejects_mismatched_runner_kind() -> None:
    handshake = LwdCloudHandshake(7, 0, 1, runner_kind="v2")
    hello = _hello()

    decision = handshake.on_hello(
        lwd_edge_identity(hello.instance_id, hello.dp_rank, hello.session_id),
        hello,
    )

    assert isinstance(decision.reply, LwdLinkReject)
    assert "v1" in decision.reply.reason
    assert "v2" in decision.reply.reason
    assert decision.registered is None


def test_edge_handshake_rejects_mismatched_runner_kind() -> None:
    handshake = LwdEdgeHandshake(_hello(), 0.1)

    with pytest.raises(LwdHandshakeError, match="v2.*v1"):
        handshake.on_reply(
            LwdLinkAccept(
                link_version=LWD_LINK_PROTOCOL_VERSION,
                instance_id=7,
                dp_rank=0,
                dp_size=1,
                session_id="session-a",
                runner_kind="v2",
            )
        )


def test_legacy_messages_default_to_v1() -> None:
    hello = LwdLinkHello(
        link_version=LWD_LINK_PROTOCOL_VERSION,
        message_version=LWD_MESSAGE_VERSION,
        instance_id=3,
        dp_rank=0,
        dp_size=1,
        session_id="session-a",
    )

    assert hello.runner_kind == "v1"
