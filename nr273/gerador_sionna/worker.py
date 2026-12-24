"""Processo isolado do Sionna. Um pedido por episódio via entrada padrão."""
import contextlib
import json
import sys
import traceback
from pathlib import Path

from gerar import Request, build, generate


def respond(stream, **fields):
    stream.write(
        (json.dumps(fields, ensure_ascii=True) + "\n").encode("ascii")
    )
    stream.flush()


def send_response(stream, h, meta):
    # O pipe do Windows pode recusar uma única escrita de centenas de MB.
    data = memoryview(h.ravel(order="F")).cast("B")
    try:
        respond(
            stream,
            kind="memory",
            config=meta,
            shape=h.shape,
            dtype=str(h.dtype),
        )
        offset = 0
        while offset < len(data):
            sent = stream.write(data[offset : offset + 65536])
            if not sent:
                raise BrokenPipeError("Envio de H sem progresso")
            offset += sent
        stream.flush()
    except Exception as exc:
        # Após o cabeçalho o leitor espera bytes binários. Encerre o pipe
        # para produzir EOF, nunca escreva uma mensagem JSON no lugar de H.
        raise BrokenPipeError("Transferência de H interrompida") from exc


def episode(line, stream):
    msg = json.loads(line)
    req = Request(
        msg["scenario"],
        msg["index"],
        seed=msg["seed"],
        grid=msg.get("grid", "legacy100"),
        positions=Path(msg["positions"]) if msg["positions"] else None,
    )
    if msg["cache_root"]:
        try:
            generate(Path(msg["cache_root"]), req)
        except FileExistsError:
            # Outra instância pode ter publicado o mesmo índice. O leitor confere os metadados.
            pass
        respond(stream, kind="file")
        return
    data = build(req)
    h = data["H"]
    meta = {
        k: v
        for k, v in data["configChannel"].items()
        if isinstance(v, (str, int, float, bool))
    }
    meta["frequencyOffsetsHz"] = data["configChannel"][
        "frequencyOffsetsHz"
    ].tolist()
    send_response(stream, h, meta)


def main():
    # A saída padrão fica reservada para o protocolo binário com o simulador.
    stream = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        import torch

        torch.set_num_threads(2)
        for line in sys.stdin.buffer:
            try:
                episode(line, stream)
            except BrokenPipeError:
                traceback.print_exc()
                break
            except Exception as exc:
                traceback.print_exc()
                respond(stream, kind="error", message=str(exc))


if __name__ == "__main__":
    main()
