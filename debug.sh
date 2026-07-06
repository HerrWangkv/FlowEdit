#!/bin/bash
docker run --gpus all -it --rm \
  -v "$(pwd)":/app \
  mv-flowedit \
  bash
