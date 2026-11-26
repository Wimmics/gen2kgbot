import re

from SPARQLWrapper import CSV, SPARQLWrapper

from app.utils.config_manager import ConfigManager
from app.utils.logger_manager import setup_logger

logger = setup_logger(__package__, __file__)


def run_sparql_query(
    config: ConfigManager, query: str, endpoint_url: str = None
) -> str:
    """
    Submit a SPARQL query to the endpoint and return the result in CSV SPARQL Results format.

    Args:
        query (str): SPARQL query to be executed

    Returns:
        str: CSV SPARQL Results (https://www.w3.org/2009/sparql/docs/csv-tsv-results/results-csv-tsv.html)

    Raises:
        ValueError: non parsable SPARQL query or any other error
    """

    if endpoint_url is None:
        endpoint_url = config.get_kg_sparql_endpoint_url()

    try:
        sparql = SPARQLWrapper(endpoint_url)
        sparql.setQuery(query)

        logger.debug(f"Submitting to SPARQL endpoint: {endpoint_url}")
        sparql.setReturnFormat(CSV)
        csv_str = sparql.query().convert().decode("utf-8")
    except Exception as e:
        logger.error(f"SPARQL query execution failed: {e}")
        raise ValueError(
            f"An error occurred while executing the SPARQL query against "
            f"{endpoint_url}: {e}"
        ) from e

    return csv_str


def find_sparql_queries(message: str) -> list[str]:
    """
    Extract, from the LLM's response, SPARQL queries embedded in a sparql markdown block.
    """
    return re.findall("```sparql(.*)```", message, re.DOTALL)


def find_json(message: str) -> list[str]:
    """
    Extract, from the LLM's response, JSON embedded in a json markdown block.
    """
    return re.findall("```json(.*)```", message, re.DOTALL)
