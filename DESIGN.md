# PawPrint Find - Design Document

## User Story

As a pet owner who has missed my pet in Austin, I want to find my pet as soon as possible, so that I can reduce the time spent searching if my pet has been taken to the shelters. Sometimes I might have difficulty describing my pet's breed, color, and age. Also, my description might differ from the records in the shelter. PawPrint will show potential matches to the owner, and identify the most relevant records. In this way, it will reduce the chance of overlooking relevant records. PawPrint Find can help the owner make faster next step decisions and reunite with the owner's missing pet.

## Design

Agent workflow: I built Pawprint Find based on the OpenAI Agents SDK and Gemini 3.5 Flash. Also, I used FastAPI to build a web application and deployed it to Google Cloud Run. The agent has three tools, search for pets’ records (search_shelter), search for pets’ information in details (get_animal_details), and draft a claim inquiry (prepare_claim_inquiry). I used dynamic instructions, so every time the agent runs, it gets today’s date and the newest shelter record data. For example, if the user says “yesterday” or “last Tuesday", the agent and user will have a consistent understanding of the date. If the user doesn’t provide any pet’s information or missing date, the agent will ask the user for more details, and do the search.

Hybrid search: To narrow down the search, the agent system will first filter shelter records by pet type, intake source, and date range. The default search range is 2 days before pet missing and 14 days after the missing date, and users can also expand the search range if needed. Since pet owners and shelter staff may use different descriptions of the same pet, I used three matching methods: First, BM25, matches keywords related to the pet’s breed and color. Second, use Vertex AI’s text-embedding-005 model to find similar descriptions. Lastly, attribute matching, use pet’s sex, age, location, and time range. Then, I used reciprocal rank fusion (RRF, k=60) to combine the rankings from these three methods.

Reranking: I used Gemini Flash-lite to rerank the top 15 candidates and provide match labels and reasons. However, LLM might incorrectly identify some animals as strong matches, so I added extra checks in the code. The agent will lower the match level, if the shelter records compared with the pet are showing obvious differences in sex, age, location, or intake time. In the end, the agent will only show at most top matches animals’ information.

Human-in-the-loop-approval: If the owner thinks a pet in the shelter record might be their missing pet, the agent could help them prepare a claim inquiry. I set up needs_approval = True, so users can edit, approve, or cancel the inquiry, but the agent can not help with sending it. Once approved, users can copy or download it and contact the shelter. Users can also call the shelter using the phone number provided on the website and ask with the Animal ID that the top matched pet was found by the agent.

Data Access and Reliability: the agent reads the pet’s intake and outcome records from DuckDB and uses precomputed embeddings for semantic search. Conversation history is stored in SQLite, and the agent does not modify shelter records data. If embedding services are failed, the system will use BM25 and attribute matching to continuing search. If the reranking failed, the system will keep the original hybrid search results.

## Evaluation

For testing, I created a silver dataset to simulate pet owners’ descriptions and introduced different levels of errors. The silver dataset was built from real Return to Owner records. Based on the date range, I used 200 cases for tuning and 400 cases for testing, to ensuring that the same animal did not appear in both datasets.

After adding the reranking, the top 1 accuracy increased from 69% to 84.3% and Recall@5 is 93.2%.

Reduced the false strong match from 25% to 5.2% on the tuning set, by improving the prompt and adding extra checks in the code.

The false strong match rate on the test set was 3.3% after improvements.

I also tested the agent using 30 conversations, and 29 out of 30 conversations cases are passed after three rounds of improvement. Manual testing also revealed three bugs that were not detected by the automated evaluation.

## Token Cost

Most of the token costs are from LLM, Embedding and Reranking. The embeddings for animal records are generated in advance to avoid repeated computations, this allows reduced token cost of each search. After three round agent evaluation, one search used about 4500 input and 1700 output tokens. My agent is using Gemini 3.5 Flash prices, that will be about $0.02 per search.

## Metrics

If this product were used in the real-world scenarios, I would measure its performance based on:

Successful reunion rate: the percentage of pet owners successfully find their missing pets.

Search latency: the time it takes for users to receive search results.

False strong match rate: the percentage of the agent incorrect labeled Strong Match.

Cost per search: the average cost of each search

## Risks

The biggest limitation is that the evaluation used simulated owner descriptions instead of real cases description, therefore, the results may differ from real-world performance.

LLM may incorrectly label an animal as a strong match, this may cause the pet’s owner to think they have already found their pet. I added extra checks in the code to reduce this risk. The agent does not confirm the animal’s identity or automatically contact the shelter.

The public dataset does not include animal photos, and shelter records may not be updated in real time. Therefore, the users will get some important information from the agent, then contact the shelter to clarify if it is the same pet.
