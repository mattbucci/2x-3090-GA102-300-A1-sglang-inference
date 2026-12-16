# Local httpbin for the psf/requests eval containers (issue #51): plain HTTP on 80, TLS on 443 with the certificate
# that local_httpbin.py generates and mounts at /certs. Built on the requests-3362 eval image because it is already
# on any host that scores SWE-bench Lite (no extra base image to pull); only its base conda Python is used.
# BASE is the image name the scorer's harness uses: the Hub name by default (namespace swebench), or
# sweb.eval.x86_64.psf__requests-3362:latest on a host that builds its eval images locally.
ARG BASE=swebench/sweb.eval.x86_64.psf_1776_requests-3362:latest
FROM ${BASE}
USER root
RUN /opt/miniconda3/bin/pip install --no-cache-dir httpbin==0.10.4 gunicorn==27.0.1 flask==3.1.3 werkzeug==3.1.9
COPY run.sh /run.sh
CMD ["/bin/bash", "/run.sh"]
