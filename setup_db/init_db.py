from app.utils.database_manager import close_db, db
from bson import ObjectId
import shutil

collections = [
    {
        "name": "users",
        "initial_data": [
            {
                "_id": ObjectId("686649779160ed2c4733657e"),
                "username": "admin",
                "disabled": False,
                "hashed_password": "$2b$12$euD6hUXofyen987Nc1ULAuJ1b4xdAw0.0Qx2SgcnQiwrGpEXt/ghW",
                "active_config_id": ObjectId("686668b8b3daabccac9fce03"),
                "sparql_chats": [],
                "free_cq_generation_left": 15,
                "free_sparql_query_answers_left": 1,
                "free_sparql_query_judging_left": 1,
            }
        ],
    },
    {
        "name": "configurations",
        "initial_data": [
            {
                "_id": ObjectId("686668b8b3daabccac9fce03"),
                "kg_full_name": "WheatGenomic Scienctific Literature Knowledge Graph",
                "kg_short_name": "d2kab",
                "kg_description": "The Wheat Genomics Scientific Literature Knowledge Graph (WheatGenomicsSLKG) is a FAIR knowledge graph that exploits the Semantic Web technologies to describe PubMed scientific articles on wheat genetics"
                + " and genomics. It represents Named Entities (NE) about genes, phenotypes, taxa and varieties, mentioned in the title and the abstract of the articles, and the relationships between wheat mentions of varieties and phenotypes.",
                "kg_sparql_endpoint_url": "https://d2kab.i3s.unice.fr/sparql",
                "ontologies_sparql_endpoint_url": "https://d2kab.i3s.unice.fr/sparql",
                "properties_qnames_info": [],
                "prefixes": {
                    "bibo": "http://purl.org/ontology/bibo/",
                    "d2kab": "http://ns.inria.fr/d2kab/",
                    "dc": "http://purl.org/dc/elements/1.1/",
                    "dcterms": "http://purl.org/dc/terms/",
                    "fabio": "http://purl.org/spar/fabio/",
                    "foaf": "http://xmlns.com/foaf/0.1/",
                    "frbr": "http://purl.org/vocab/frbr/core#",
                    "obo": "http://purl.obolibrary.org/obo/",
                    "oio": "http://www.geneontology.org/formats/oboInOwl#",
                    "oa": "http://www.w3.org/ns/oa#",
                    "owl": "http://www.w3.org/2002/07/owl#",
                    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
                    "schema": "http://schema.org/",
                    "skos": "http://www.w3.org/2004/02/skos/core#",
                    "xsd": "http://www.w3.org/2001/XMLSchema#",
                    "wto": "http://opendata.inrae.fr/wto/",
                },
                "ontology_named_graphs": [
                    "http://ns.inria.fr/d2kab/graph/wheatgenomicsslkg",
                    "http://ns.inria.fr/d2kab/ontology/wto/v3",
                    "http://purl.org/dc/elements/1.1/",
                    "http://purl.org/dc/terms/",
                    "http://purl.org/obo/owl/",
                    "http://purl.org/ontology/bibo/",
                    "http://purl.org/spar/fabio",
                    "http://purl.org/vocab/frbr/core#",
                    "http://www.w3.org/2002/07/owl#",
                    "http://www.w3.org/2004/02/skos/core",
                    "http://www.w3.org/ns/oa#",
                ],
                "excluded_classes_namespaces": [],
                "data_directory": "./data",
                "class_embeddings_subdir": "classes_with_instance_nomic",
                "property_embeddings_subdir": "properties_nomic",
                "queries_embeddings_subdir": "sparql_queries_nomic",
                "temp_directory": "./tmp",
                "max_similar_classes": 10,
                "expand_similar_classes": False,
                "class_context_format": "turtle",
                "seq2seq_models": {
                    "deepseek-v4.1@openrouter": {
                        "server_type": "openrouter",
                        "id": "deepseek/deepseek-v4.1-flash-1017",
                        "base_url": "https://openrouter.ai/api/v1",
                    },
                    # "gemma-3_4b@local": {
                    #     "server_type": "ollama",
                    #     "id": "gemma3:4b",
                    #     "temperature": 0,
                    #     "max_retries": 3,
                    #     "top_p": 0.95,
                    # },
                },
                "text_embedding_models": {
                    "nomic-embed-text_faiss@local": {
                        "server_type": "ollama-embeddings",
                        "id": "nomic-embed-text",
                        "vector_db": "faiss",
                    },
                    "mxbai-embed-large_faiss@local": {
                        "server_type": "ollama-embeddings",
                        "id": "mxbai-embed-large",
                        "vector_db": "faiss",
                    },
                    "nomic-embed-text_chroma@local": {
                        "server_type": "ollama-embeddings",
                        "id": "nomic-embed-text",
                        "vector_db": "chroma",
                    },
                },
                "scenario_1": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "ask_question": "deepseek-v4.1@openrouter",
                },
                "scenario_2": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "generate_query": "deepseek-v4.1@openrouter",
                    "interpret_results": "deepseek-v4.1@openrouter",
                },
                "scenario_3": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "generate_query": "deepseek-v4.1@openrouter",
                    "interpret_results": "deepseek-v4.1@openrouter",
                    "text_embedding_model": "nomic-embed-text_faiss@local",
                },
                "scenario_4": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "generate_query": "deepseek-v4.1@openrouter",
                    "interpret_results": "deepseek-v4.1@openrouter",
                    "text_embedding_model": "nomic-embed-text_faiss@local",
                },
                "scenario_5": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "generate_query": "deepseek-v4.1@openrouter",
                    "interpret_results": "deepseek-v4.1@openrouter",
                    "text_embedding_model": "nomic-embed-text_faiss@local",
                },
                "scenario_6": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "generate_query": "deepseek-v4.1@openrouter",
                    "interpret_results": "deepseek-v4.1@openrouter",
                    "text_embedding_model": "nomic-embed-text_faiss@local",
                },
                "scenario_7": {
                    "validate_question": "deepseek-v4.1@openrouter",
                    "generate_query": "deepseek-v4.1@openrouter",
                    "judge_query": "deepseek-v4.1@openrouter",
                    "judge_regenerate_query": "deepseek-v4.1@openrouter",
                    "interpret_results": "deepseek-v4.1@openrouter",
                    "text_embedding_model": "nomic-embed-text_faiss@local",
                    "judging_grade_threshold_retry": 8,
                    "judging_grade_threshold_run": 5,
                },
            }
        ],
    },
]


def initialize_database():

    for col in collections:
        name = col["name"]
        initial_data = col["initial_data"]

        if name not in db.list_collection_names():
            db.create_collection(name)
            print(f"📁 Created collection: {name}")
        else:
            print(f"ℹ️ Collection already exists: {name}")

        if db[name].count_documents({}) == 0:
            db[name].insert_many(initial_data)
            print(f"✅ Inserted initial data into: {name}")
        else:
            print(f"⚠️ Collection '{name}' already has data. Skipping initial insert.")

    close_db()
    print("🔌 MongoDB connection closed")


def copy_default_embeddings():
    source_folder = "setup_db/data"
    destination_folder = "data"

    # This copies everything from source to destination
    shutil.copytree(source_folder, destination_folder, dirs_exist_ok=True)


def main():
    copy_default_embeddings()
    initialize_database()


if __name__ == "__main__":
    main()
