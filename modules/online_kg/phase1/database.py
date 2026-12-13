"""Run Neo4j embedded in a dedicated local store, or use the project's HTTP client."""
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from modules.neo4j.query import Neo4jQueryClient, Neo4jQueryError
from modules.rag.documents import ROOT
from .extract import encode


class EmbeddedClient:
    def __init__(self, process):
        self.process = process

    def run(self, statement, parameters=None):
        self.process.stdin.write(encode({"query": statement, "params": parameters or {}}) + "\n")
        self.process.stdin.flush()
        for line in self.process.stdout:
            if line.startswith(("[", '"')):
                result = json.loads(line)
                if isinstance(result, str):
                    raise Neo4jQueryError(result)
                return result
        raise RuntimeError("Neo4j 进程提前退出")


@contextmanager
def database(cache, embedded):
    if not embedded:
        client = Neo4jQueryClient.from_config()
        client.endpoint = client.endpoint.replace('/db/acr-hazop/', '/db/kg-rag/')
        yield client
        return
    desktop = Path.home() / "Library/Application Support/neo4j-desktop/Application"
    lib = os.getenv("HAZOP_TEST_NEO4J_LIB") or next((desktop / "Data/dbmss").glob("*/lib"))
    java = os.getenv("HAZOP_TEST_JAVA") or next((desktop / "Cache/runtime").glob("*/Contents/Home/bin/java"))
    jars = str(Path(lib) / "*")
    subprocess.run(["javac", "-proc:none", "-cp", jars, "-d", str(cache),
                    str(ROOT / "agent/tests/Embedded.java")], check=True)
    command = [str(java), "-Xmx850m", "-cp", os.pathsep.join([str(cache), jars]),
               "Embedded", str(cache / "neo4j")]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        try:
            yield EmbeddedClient(process)
        finally:
            process.stdin.close()
            process.wait(timeout=60)
