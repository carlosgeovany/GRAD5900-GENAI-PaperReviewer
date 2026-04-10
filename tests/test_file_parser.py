from utils.file_parser import parse_uploaded_file


def test_parse_txt_file():
    content = b"This is a test paper."
    parsed = parse_uploaded_file("sample.txt", content)

    assert parsed.file_type == "txt"
    assert "test paper" in parsed.text
