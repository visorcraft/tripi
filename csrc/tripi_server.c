/*
 * tripi_server.c - Thin CLI entrypoint for tripi-server.
 *
 * All HTTP/HTTPS route handlers, lifecycle management, model management wiring,
 * reusable loopback API, and CLI implementation live in csrc/tripi_server_app.{h,c}.
 */
#include "tripi_server_app.h"

int main(int argc, char **argv) {
    return tripi_server_app_main(argc, argv);
}
