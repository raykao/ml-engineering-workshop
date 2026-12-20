"""Tests for Day 95's PII and secret scanner."""

from __future__ import annotations

import pytest

from labs.week_19 import safety as s

FAKE_GH_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"   # 36 chars after the prefix; not real


@pytest.mark.parametrize("number,valid", [
    ("4111 1111 1111 1111", True),        # standard Visa test number
    ("5500-0000-0000-0004", True),        # Mastercard test number
    ("4111 1111 1111 1112", False),       # one digit off
    ("1234", False),                      # too short
])
def test_luhn(number, valid):
    assert s.luhn_valid(number) is valid


@pytest.mark.parametrize("text,kind", [
    ("contact me at jane.doe+gh@example.com please", "email"),
    ("card 4111 1111 1111 1111 exp 12/29", "credit_card"),
    ("SSN 123-45-6789 on file", "us_ssn"),
    ("call (425) 555-0100 today", "phone"),
    ("server at 10.0.12.254 is down", "ipv4"),
    (f"export GITHUB_TOKEN={FAKE_GH_TOKEN}", "github_token"),
    ("aws_access_key_id = AKIAIOSFODNN7EXAMPLE", "aws_access_key"),
    ("-----BEGIN OPENSSH PRIVATE KEY-----", "private_key"),
])
def test_scan_finds_each_kind(text, kind):
    assert [f.kind for f in s.scan(text)] == [kind]


@pytest.mark.parametrize("text", [
    "Upgraded from v1.6.7 to v1.7.0 and it hangs",       # version numbers are not IPs
    "build 4111 1111 1111 1112 failed",                  # fails Luhn
    "address 999.10.10.10 is invalid",                   # octet out of range
    "issue #1234567890123 mentioned in commit abcdef",   # long number, fails Luhn
    "see docs at https://example.com/page",              # no email
])
def test_scan_ignores_look_alikes(text):
    assert s.scan(text) == []


def test_redact_replaces_every_finding_with_a_typed_placeholder():
    text = "Email bob@example.org or call 425-555-0100; token " + FAKE_GH_TOKEN
    assert s.redact(text) == "Email [EMAIL] or call [PHONE]; token [GITHUB_TOKEN]"


def test_pii_rate():
    assert s.pii_rate(["clean text", "mail a@b.co", "also clean", "ip 8.8.8.8"]) == 0.5
