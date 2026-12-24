from scripts.vnc_rfb_client import decode_bgrx, key_event, pointer_event


def test_decode_bgrx_uses_rfb_little_endian_true_colour() -> None:
    image = decode_bgrx(
        bytes(
            [
                0, 0, 255, 0,
                0, 255, 0, 0,
            ]
        ),
        width=2,
        height=1,
    )

    assert image.size == (2, 1)
    assert list(image.getdata()) == [(255, 0, 0), (0, 255, 0)]


def test_pointer_event_encodes_mask_and_coordinates() -> None:
    assert pointer_event(1, 258, 513) == bytes([5, 1, 1, 2, 2, 1])


def test_key_event_encodes_ascii_keysym() -> None:
    assert key_event(True, ord("A")) == bytes([4, 1, 0, 0, 0, 0, 0, 65])
    assert key_event(False, ord("A")) == bytes([4, 0, 0, 0, 0, 0, 0, 65])
