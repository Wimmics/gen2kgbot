"""
This module generates a textual description of the classes in the form (class uri, label, description),
and of the properties in the form (property uri, label, description).
These descriptions will be used later on to compute per-class text embeddings.

The ontology classes and properties are retrieved from the KG SPARQL endpoint (param: kg_sparql_endpoint_url),
or from a separate SPARQL endpoint if defined (param: ontologies_sparql_endpoint_url).

Output files are generated in directory `{data_directory}/{KG short name}/preprocessing`. By default these are:
- `properties_description.txt`: description of all the properties found in the ontologies;
- `classes_description.txt`: description of all the classes found in the ontologies;
- `classes_with_instances_description.txt`: subset of `classes_description.txt` with the classes that have at least one instance in the KG.

If the output files already exist, they are simply reloaded.

In addition file `<kg short name>_classes_with_instances.txt` is generated in the temporary directory,
it lists the classes that have at least one instance in the KG.

The configuration file (default: `config/params.yaml`) prodives the SPARQL endpoint(s) and known prefixes.
"""

from argparse import Namespace, ArgumentParser
import os
import time
from app.utils.config_manager import ConfigManager
from app.utils.construct_util import ConstructUtil, run_sparql_query
from app.utils.logger_manager import setup_logger


logger = setup_logger(__package__, __file__)


get_classes_query = """
SELECT DISTINCT
    ?class
    (GROUP_CONCAT(DISTINCT ?lbl_str; SEPARATOR=", ") as ?label)
    (GROUP_CONCAT(DISTINCT ?comment_str; SEPARATOR=", ") as ?description)

{from_clauses}
WHERE {
    { ?class a owl:Class . } UNION { ?class a rdfs:Class . }
    FILTER(isIRI(?class))   # Ignore anonymous classes that are mostly owl constructs

    OPTIONAL {
        { SELECT DISTINCT ?class ?lbl WHERE {
          { ?class rdfs:label ?lbl }
          UNION
          { ?class skos:prefLabel ?lbl }
          UNION
          { ?class skos:altLabel ?lbl }
          UNION
          { ?class schema:name ?lbl }
          UNION
          { ?class schema:alternateName ?lbl }
          UNION
          { ?class obo:IAO_0000118 ?lbl }       # alt label
          UNION
          { ?class obo:OBI_9991118 ?lbl }       # IEDB alternative term
          UNION
          { ?class obo:OBI_0001847 ?lbl }       # ISA alternative term
        }}
     }
     BIND(COALESCE(str(?lbl), "None") as ?lbl_str)

    OPTIONAL {
         { SELECT DISTINCT ?class ?comment WHERE {
          { ?class rdfs:comment ?comment }
          UNION
          { ?class skos:definition ?comment }
          UNION
          { ?class dc:description ?comment }
          UNION
          { ?class dcterms:description ?comment }
          UNION
          { ?class schema:description ?comment }
          UNION
          { ?class obo:IAO_0000115 ?comment }   # definition
          }}
     }
      BIND(COALESCE(str(?comment), "None") as ?comment_str)

    #FILTER (?comment_str != "None" && ?lbl_str != "None")   # removes lots of deprecated classes, but is it a good idea?

} GROUP BY ?class
"""


get_classes_with_instances_query = """
SELECT distinct ?class WHERE { ?s a ?class. }
"""

get_properties_query = """
SELECT DISTINCT
    ?prop
    ?domain ?domain_lbl ?range ?range_lbl
    (GROUP_CONCAT(DISTINCT ?lbl_str; SEPARATOR=", ") as ?label)
    (GROUP_CONCAT(DISTINCT ?comment_str; SEPARATOR=", ") as ?description)

{from_clauses}
WHERE {
    {
        { ?prop a owl:ObjectProperty. }
        UNION
        { ?prop a owl:DataTypeProperty. }
        UNION
        { ?prop a rdf:Property. }
        UNION
        { ?prop rdfs:subPropertyOf []. }
        UNION
        { ?prop rdf:Property []. }
     }

       OPTIONAL {
        ?prop rdfs:domain ?domain. FILTER(isIRI(?domain))
        OPTIONAL { ?domain rdfs:label ?domain_lbl }
    }
    OPTIONAL {
        ?prop rdfs:range ?range. FILTER(isIRI(?range))
        OPTIONAL { ?range rdfs:label ?range_lbl }
    }

    OPTIONAL {
         { SELECT DISTINCT ?prop ?lbl WHERE {
          { ?prop rdfs:label ?lbl }
          UNION
          { ?prop skos:prefLabel ?lbl }
          UNION
          { ?prop skos:altLabel ?lbl }
          UNION
          { ?prop schema:name ?lbl }
          UNION
          { ?prop schema:alternateName ?lbl }
          UNION
          { ?prop obo:IAO_0000118 ?lbl }       # alt label
          UNION
          { ?prop obo:OBI_9991118 ?lbl }       # IEDB alternative term
          UNION
          { ?prop obo:OBI_0001847 ?lbl }       # ISA alternative term
          }}
     }
     BIND(COALESCE(str(?lbl), "None") as ?lbl_str)

    OPTIONAL {
         { SELECT DISTINCT ?prop ?comment WHERE {
          { ?prop rdfs:comment ?comment }
          UNION
          { ?prop skos:definition ?comment }
          UNION
          { ?prop dc:description ?comment }
          UNION
          { ?prop dcterms:description ?comment }
          UNION
          { ?prop schema:description ?comment }
          UNION
          { ?prop orkgp:description ?comment }
          UNION
          { ?prop obo:IAO_0000115 ?comment }   # definition
          }}
     }
      BIND(COALESCE(str(?comment), "None") as ?comment_str)

    #FILTER (?comment_str != "None" && ?lbl_str != "None")

} GROUP BY ?prop ?domain ?domain_lbl ?range ?range_lbl
"""


def setup_cli() -> Namespace:
    parser = ArgumentParser(
        description="Generate a textual description of the classes and properties found in the ontologies."
    )
    parser.add_argument(
        "-p",
        "--params",
        type=str,
        help="Custom configuration file. Default: to config/params.yaml.",
    )
    parser.add_argument(
        "--classes",
        type=str,
        help='Output file for the description of the classes. Will be created in "{data_directory}/{KG short name}/preprocessing". Default: "classes_description.txt"',
        default="classes_description.txt",
    )
    parser.add_argument(
        "--classes_with_instances",
        type=str,
        help='Output file for the description of the classes that have at least one instance. Will be created in "{data_directory}/{KG short name}/preprocessing". Default: "classes_with_instances_description.txt"',
        default="classes_with_instances_description.txt",
    )
    parser.add_argument(
        "--properties",
        type=str,
        help='Output file for the description of the properties. Will be created in "{data_directory}/{KG short name}/preprocessing". Default: "properties_description.txt"',
        default="properties_description.txt",
    )
    parser.add_argument("app.api.q2forge_api:app", nargs="?", help="Run the API")
    parser.add_argument("--reload", nargs="?", help="Debug mode")
    return parser.parse_args()


def save_to_txt(filename: str, data: list):
    """
    Utilitary function to save a list to a text file
    """
    with open(filename, "w", encoding="utf-8") as f:
        for result in data:
            f.write(f"{result}\n")
        f.close()


class GenDescriptions:
    """
    Utility class for generating descriptions of classes and properties to be embedded later.
    """

    def __init__(self, config: ConfigManager, constructUtil: ConstructUtil):
        self.config = config
        self.constructUtil = constructUtil

    def make_classes_description(self) -> list[tuple]:
        """
        Get a description of all the classes from the ontologies as tuples (class uri, label, description).
        The URIs are prefixed based on the prefixes defined in the config file.

        Data is either read from an existing file or from the SPARQL endpoint and saved in a file.

        The query is done against the SPARQL endpoint that contains the ontologies
        (ontologies_sparql_endpoint_url), which may be the same as the one that hosts
        the KG itself (kg_sparql_endpoint_url), or not.

        Returns:
            list[tuple]: list of tuples (class uri, label, description)
        """
        results = []

        ontology_named_graphs = self.config.get_ontology_named_graphs()

        if len(ontology_named_graphs) == 0:
            logger.info(
                "No ontology named graph defined in the configuration. Using default graph."
            )

            query = self.config.get_prefixes_as_sparql()

            query += get_classes_query.replace("{from_clauses}", "")
            _sparql_results = run_sparql_query(
                query, self.config.get_ontologies_sparql_endpoint_url(), timeout=3600
            )
            if _sparql_results is not None:
                for result in _sparql_results:
                    if (
                        "class" in result.keys()
                        and "label" in result.keys()
                        and "description" in result.keys()
                    ):
                        label = result["label"]["value"]
                        if label == "None":
                            label = None

                        descr = result["description"]["value"]
                        if descr == "None":
                            descr = None

                        results.append(
                            (
                                self.constructUtil.fulliri_to_prefixed(
                                    result["class"]["value"]
                                ),
                                label,
                                descr,
                            )
                        )
                    else:
                        logger.warning(f"Unexpected SPARQL result format: {result}")

                logger.info(
                    f"Retrieved {len(_sparql_results)} classes from the default graph."
                )
        else:
            for ng in ontology_named_graphs:
                logger.info(
                    f"Creating class description for the ontology named graph: {ng}"
                )

                query = self.config.get_prefixes_as_sparql()

                query += get_classes_query.replace("{from_clauses}", f"FROM <{ng}>\n")
                _sparql_results = run_sparql_query(
                    query, self.config.get_ontologies_sparql_endpoint_url(), timeout=3600
                )
                if _sparql_results is not None:
                    for result in _sparql_results:
                        if (
                            "class" in result.keys()
                            and "label" in result.keys()
                            and "description" in result.keys()
                        ):
                            label = result["label"]["value"]
                            if label == "None":
                                label = None

                            descr = result["description"]["value"]
                            if descr == "None":
                                descr = None

                            results.append(
                                (
                                    self.constructUtil.fulliri_to_prefixed(
                                        result["class"]["value"]
                                    ),
                                    label,
                                    descr,
                                )
                            )
                        else:
                            logger.warning(f"Unexpected SPARQL result format: {result}")

                    logger.info(
                        f"Retrieved {len(_sparql_results)} classes from named graph {ng}."
                    )

        return results

    def make_properties_description(self) -> list[tuple]:
        """
        Get a description of all the properties from the ontologies as tuples (prop uri, label, description).
        The URIs are prefixed based on the prefixes defined in the config file.

        Data is either read from an existing file or from the SPARQL endpoint and saved in a file.

        The query is done against the SPARQL endpoint that contains the ontologies
        (ontologies_sparql_endpoint_url), which may be the same as the one that hosts
        the KG itself (kg_sparql_endpoint_url), or not.

        Returns:
            list[tuple]: list of tuples (prop uri, label, description)
        """
        results = []
        query = self.config.get_prefixes_as_sparql() + get_properties_query.replace(
            "{from_clauses}", self.config.get_ontology_named_graphs_as_from()
        )
        _sparql_results = run_sparql_query(
            query, self.config.get_ontologies_sparql_endpoint_url(), timeout=3600
        )
        if _sparql_results is not None:
            for result in _sparql_results:
                if (
                    "prop" in result.keys()
                    and "label" in result.keys()
                    and "description" in result.keys()
                ):

                    domain_range = ""

                    domain = ""
                    if "domain_lbl" in result.keys():
                        domain += result["domain_lbl"]["value"]
                        if "domain" in result.keys():
                            domain += f" ({result["domain"]["value"]})"
                    else:
                        if "domain" in result.keys():
                            domain += result["domain"]["value"]
                    if domain.strip() != "":
                        domain_range += f"The subject of this property is a {self.constructUtil.fulliri_to_prefixed(domain.strip())}. "

                    range = ""
                    if "range_lbl" in result.keys():
                        range += result["range_lbl"]["value"]
                        if "range" in result.keys():
                            range += f" ({result["range"]["value"]})"
                    else:
                        if "range" in result.keys():
                            range += result["range"]["value"]
                    if range.strip() != "":
                        domain_range += f"The object of this property is a {self.constructUtil.fulliri_to_prefixed(range.strip())}."

                    label = ""
                    if result["label"]["value"] != "None":
                        label = result["label"]["value"] + ". "
                    if domain_range != "":
                        label += domain_range
                    if label.strip() == "":
                        label = None

                    descr = result["description"]["value"]
                    if descr == "None":
                        descr = None

                    results.append(
                        (
                            self.constructUtil.fulliri_to_prefixed(
                                result["prop"]["value"]
                            ),
                            label,
                            descr,
                        )
                    )
                else:
                    logger.warning(f"Unexpected SPARQL result format: {result}")

        results = list(set(results))  # remove duplicates
        return results

    def get_classes_with_instances(self) -> list[str]:
        """
        Retrieve the list of classes that have at least one instance in the KG.
        The class URIs are prefixed based on the prefixes defined in the config file.

        Data is either read from an existing file if found, or from the SPARQL endpoint and saved in a file.

        Returns:
            list[str]: list of the class URIS (with prefixed)
        """
        results = []
        _sparql_results = run_sparql_query(
            get_classes_with_instances_query,
            self.config.get_kg_sparql_endpoint_url(),
            timeout=3600,
        )
        if _sparql_results is not None:
            for result in _sparql_results:
                if "class" in result.keys():
                    results.append(
                        self.constructUtil.fulliri_to_prefixed(result["class"]["value"])
                    )
                else:
                    logger.warning(f"Unexpected SPARQL result format: {result}")
        return results

    def generate_descriptions(self):

        # Parse the command line arguments
        args = setup_cli()

        # # Load the configuration
        # self.config.read_configuration(args)

        # Collect the description of the properties and save them
        descr_txt_file = os.path.join(
            self.config.get_preprocessing_directory(), args.properties
        )
        descriptions = []
        if os.path.exists(descr_txt_file):
            logger.info(f"Reading property descriptions from {descr_txt_file}")
            f = open(descr_txt_file, "r", encoding="utf8")
            descriptions = [eval(line) for line in f.readlines()]
            f.close()
        else:
            logger.info("Retrieving property descriptions from the SPARQL endpoint")
            descriptions = self.make_properties_description()
            save_to_txt(descr_txt_file, descriptions)

        logger.info(
            f"Retrieved {len(descriptions)} (property,label,description) tuples."
        )

        # Collect the description of the classes and save them
        descr_txt_file = os.path.join(
            self.config.get_preprocessing_directory(), args.classes
        )
        descriptions = []
        if os.path.exists(descr_txt_file):
            logger.info(f"Reading class descriptions from {descr_txt_file}")
            f = open(descr_txt_file, "r", encoding="utf8")
            descriptions = [eval(line) for line in f.readlines()]
            f.close()
        else:
            logger.info("Retrieving class descriptions from the SPARQL endpoint")
            descriptions = self.make_classes_description()
            save_to_txt(descr_txt_file, descriptions)

        logger.info(f"Retrieved {len(descriptions)} (class,label,description) tuples.")

        # Retrieve the URIs of the classes with at least 1 instance in the KG
        classes_with_instances_file = os.path.join(
            self.config.get_temp_directory(),
            self.config.get_kg_short_name() + "_classes_with_instances.txt",
        )
        classes_with_instances = []
        if os.path.exists(classes_with_instances_file):
            logger.info(
                f"Reading classes with instances from {classes_with_instances_file}."
            )
            f = open(classes_with_instances_file, "r", encoding="utf8")
            classes_with_instances = [line.strip() for line in f.readlines()]
            f.close()
        else:
            logger.info("Retrieving classes with instances from the SPARQL endpoint")
            classes_with_instances = self.get_classes_with_instances()
            save_to_txt(classes_with_instances_file, classes_with_instances)
            logger.info(
                f"Saved classes with instances to {classes_with_instances_file}."
            )
        logger.info(f"Retrieved {len(classes_with_instances)} classes with instances.")

        # Filter classes_description to keep only the classes with instances
        classes_description_filtered = []
        for c in descriptions:
            if c[0] in classes_with_instances:
                classes_description_filtered.append(c)
            else:
                logger.debug(f"Ignoring empty class {c[0]}")

        logger.info(
            f"Keeping {len(classes_description_filtered)} classes after removing those with no instance."
        )
        classes_with_instances_description_file = os.path.join(
            self.config.get_preprocessing_directory(),
            args.classes_with_instances,
        )
        save_to_txt(
            classes_with_instances_description_file, classes_description_filtered
        )


if __name__ == "__main__":
    start_time = time.time()

    config = ConfigManager()
    config.read_configuration(setup_cli())
    constructUtil = ConstructUtil(config)
    gen_descriptions = GenDescriptions(config=config, constructUtil=constructUtil)
    gen_descriptions.generate_descriptions()

    end_time = time.time()
    execution_time_ms = (end_time - start_time) * 1000
    logger.info(f"Execution time: {execution_time_ms:.1f} ms")
