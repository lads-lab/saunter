# saunter v1.0
Generate walking routes that fit your time budget and pass as many landmarks as possible, built on OpenStreetMap data and orienteering-problem solvers.

Given a starting point and a time budget of M minutes, this tool plans a walking route through a city that visits as many interesting landmarks and attractions as it can, including a little time at each stop. It pulls points of interest from OpenStreetMap and Wikidata, scores them by importance, computes real walking times over the street network, and then solves an orienteering problem to choose and order the stops. Results are shown on an interactive map and can be exported as GPX. 
