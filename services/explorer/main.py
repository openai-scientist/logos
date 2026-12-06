import os


def main() -> None:
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.environ.get("EXPLORER_HOST", "0.0.0.0"),
        port=int(os.environ.get("EXPLORER_PORT", "8004")),
    )


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
