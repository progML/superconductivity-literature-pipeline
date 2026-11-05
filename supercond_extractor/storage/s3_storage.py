"""Create S3-compatible clients, paginate PDF keys, close downloaded streams, and map arXiv identifiers to object keys.

See docs/modules.md and docs/reproducibility.md for provenance and limits.
"""

import re
from pathlib import Path
from collections.abc import Iterator

import boto3


def get_s3_client(endpoint: str, key: str, secret: str):
    """Создает S3-клиент для подключения к объектному хранилищу."""

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key,
        aws_secret_access_key=secret,
    )


def list_pdfs(s3, bucket: str, prefix: str = "") -> Iterator[str]:
    """Постранично возвращает ключи PDF-файлов из S3-бакета.

    Возвращаются только ключи, которые заканчиваются на .pdf.
    """

    continuation_token = None

    while True:
        kwargs = {
            "Bucket": bucket,
            "MaxKeys": 1000,
            "Prefix": prefix,
        }
        if continuation_token:
            kwargs["ContinuationToken"] = continuation_token

        response  = s3.list_objects_v2(**kwargs)

        for obj in response .get("Contents", []):
            key = obj["Key"]

            if key.lower().endswith(".pdf"):
                yield key

        if response .get("IsTruncated"):
            continuation_token = response .get("NextContinuationToken")
        else:
            break


def load_pdf_bytes(s3, bucket: str, key: str) -> bytes:
    """Загружает PDF из S3 и возвращает его содержимое в виде байтов."""

    obj = s3.get_object(Bucket=bucket, Key=key)
    body = obj["Body"]

    try:
        return body.read()
    finally:
        body.close()


def key_to_arxiv_id(key: str) -> str:
    """Извлекает arXiv ID из S3-ключа PDF-файла.

    Примеры:
        pdf/0704.0093.pdf -> 0704.0093
        pdf/supr-con_9609001.pdf -> supr-con/9609001
    """

    name = Path(key).stem

    if re.fullmatch(r"[A-Za-z][A-Za-z.-]*_\d{7}(?:v\d+)?", name):
        prefix, rest = name.split("_", 1)
        return f"{prefix}/{rest}"

    return name


def arxiv_id_to_key(arxiv_id: str, prefix: str = "pdf/") -> str:
    """Собирает S3-ключ PDF-файла по arXiv ID.

    Примеры:
        0704.0093 -> pdf/0704.0093.pdf
        0704.0093.pdf -> pdf/0704.0093.pdf
        supr-con/9609001 -> pdf/supr-con_9609001.pdf
        pdf/0704.0093.pdf -> pdf/0704.0093.pdf
    """

    value = arxiv_id.strip().replace("\\", "/")
    if not value:
        raise ValueError("empty arXiv id")

    normalized_prefix = prefix or ""
    if normalized_prefix and not normalized_prefix.endswith("/"):
        normalized_prefix += "/"

    # Уже передал S3-ключ или имя PDF-файла.
    if value.lower().endswith(".pdf"):
        if "/" in value or not normalized_prefix:
            return value
        return normalized_prefix + value

    filename = value.replace("/", "_") + ".pdf"
    return normalized_prefix + filename

