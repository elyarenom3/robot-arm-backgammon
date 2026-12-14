# wildbg's HTTP server, as a second engine: `--engines wildbg` in scripts/bench_engines.py,
# and `wildbg` anywhere an engine spec goes.
#
#   docker build -t wildbg -f docker/wildbg.Dockerfile docker
#   docker run -d --name wildbg -p 8082:8082 wildbg
#
# Two things differ from wildbg's own Dockerfile. It pins a Rust older than its
# dependencies now want. And the nets in its repo are small placeholders ("small and
# weaker", says its training guide): built as is, it plays at about PR 15. The real
# nets live in wildbg-training, so I fetch the newest contact and race nets from there
# and compile them in instead. Both commits are pinned.
FROM rust:1 AS build
ARG WILDBG_COMMIT=d000b0e3c9b143640636882a657f27e67c89361f
ARG NETS_COMMIT=3c9f2655bd7ca26e4991af24732004a2a425a061
ARG NETS=https://raw.githubusercontent.com/carsten-wenderdel/wildbg-training/${NETS_COMMIT}/data
RUN git clone https://github.com/carsten-wenderdel/wildbg.git /src \
 && git -C /src checkout ${WILDBG_COMMIT}
ADD ${NETS}/0021/contact.onnx /src/neural-nets/contact.onnx
ADD ${NETS}/0022/race.onnx /src/neural-nets/race.onnx
WORKDIR /src
# Just the web server; the nets are compiled into it.
RUN cargo build --release -p web --bin server

FROM debian:trixie-slim
WORKDIR /app
COPY --from=build /src/target/release/server .
EXPOSE 8082
ENTRYPOINT ["./server"]
CMD ["--port", "8082", "--address", "0.0.0.0"]
