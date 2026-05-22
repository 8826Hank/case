# Dynamic Knowledge Graph Framework (DKGF)  
This is a framework implemented in Python and Neo4j for creating dynamic knowledge graphs. You can use this framework to make LLMs exhibit more human-like attributes.

## Features
- Provide the AI model with the ability for dynamic memory.
- Generate action guidelines based on fuzzy concepts through memory compression.
- Enable the AI to have a "personality" similar to that of humans.  
>This is our conceptual flowchart.
>!["mem_units"](src/readme_src/memory_units.png)  
>!["mem_flowchart"](src/readme_src/memory_flowchart.png)

## Requirements
- We primarily use the LlamaIndex library to invoke language models and Neo4j to store the knowledge graph. We provide a `requirements.txt` to install the required libraries.  
You just need to run the following command:  
    ```bash
    pip install -r requirements.txt
    ```
- If you don’t have Neo4j yet, we also provide a `docker-compose.yml` file that allows you to quickly deploy Neo4j on your local machine.  
You just need to run the following command:
    ```bash
    docker-compose up -d
    ```
## Use an overview

## Troubleshooting
If you encounter any issues or have any questions while using this framework, please email sh10230825@gmail.com, and I will respond to you as soon as possible.
