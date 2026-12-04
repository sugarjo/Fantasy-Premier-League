import os
import re
import requests
import json

import pandas as pd
import numpy as np
from datetime import datetime
import pytz

from pandas.api.types import CategoricalDtype
import time

import difflib
from difflib import SequenceMatcher


#old office PC
directories = r'C:\Users\jorgels\GitHub\Fantasy-Premier-League\data'
try:
    folders = os.listdir(directories)
    main_directory = r'C:\Users\jorgels\GitHub\Fantasy-Premier-League'
    
    
#laptop
except:
    directories = r'C:\Users\jorgels\Git\Fantasy-Premier-League\data'
    folders = os.listdir(directories)
    main_directory = r'C:\Users\jorgels\Git\Fantasy-Premier-League'


season = "2026-27"

build_from_scratch = True
check_last_data = False

temporal_window = 9
    

# Function to correct string_team based on the majority
def correct_string_team(group):
    fixture, string_opp_team = group.name
    group['fixture'] = fixture
    group['string_opp_team'] = string_opp_team
    # Count occurrences of each string_team
    counts = group['string_team'].value_counts()
    majority_team = counts.idxmax()  # Get the majority string_team
    # Replace incorrect string_team with the majority_team
    group['string_team'] = majority_team
    return group


def sequence_matcher_similarity(s1, s2):
    similarity = SequenceMatcher(None, ' '.join(sorted(s1.split())), ' '.join(sorted(s2.split()))).ratio()
    first_name_similarity = SequenceMatcher(None, s1.split()[0], s2.split()[0]).ratio()
    if len(s1.split()) > 1 and len(s2.split()) > 1:
        second_name_similarity = SequenceMatcher(None, s1.split()[1], s2.split()[1]).ratio()
    else:
        second_name_similarity = np.nan

    return similarity, first_name_similarity, second_name_similarity
    
def clean_string(input_string):
    # Replace underscores with spaces
    cleaned_string = input_string.replace('_', ' ')
    #cleaned_string = cleaned_string.replace("'", "")
    # Remove all numbers
    cleaned_string = re.sub(r'\d+', '', cleaned_string)
    return cleaned_string.strip()  # Optional: strip leading/trailing spaces

static_path = os.path.join(directories, f'{season}\static_{season}.json')

if check_last_data:
    
    print('Scrap static game info')
    url = 'https://fantasy.premierleague.com/api/bootstrap-static/'
    r = requests.get(url)
    static = r.json()
    static_df = pd.DataFrame(static['elements'])
        

    #scrap fantasy data:
    #get current names
    #get statistics of all players

    
    # Save to a JSON file
    with open(static_path, 'w') as json_file:
        json.dump(static, json_file)
    
    #loop players
    #store to only scrap once
    players = []
    print('Scrap player info')
    for player_id in static_df.iterrows():
        
        if player_id[1].minutes == 0:
            continue
        # if element["web_name"] == 'Pickford':
        #     k = element
    
        downloaded = False
        while not downloaded:
            try:
                url = 'https://fantasy.premierleague.com/api/element-summary/' + str(player_id[1].id)
                r = requests.get(url)
                player = r.json()
                downloaded = True
                
                player["id"] = player_id[1].id
                
                # Save to a JSON file
                
                filename = os.path.join(directories, f'{season}\players\{player_id[1].id}_{season}.json')
                with open(filename , 'w') as json_file:
                    json.dump(player, json_file)
                    
                #only append when the download succeeded
                players.append(player)
            except:
                print('Error in download')
                time.sleep(30)
                
        
    #download gw
    print('Scrap fixtures and gameweeks')
    for i in range(1, 39):
        url = 'https://fantasy.premierleague.com/api/fixtures' + '?event=' + str(i)
        r = requests.get(url)
        #has the length of matches (10)
        gw = r.json()
        
        # Save to a JSON file
        filename = os.path.join(directories, f'{season}\\fixtures\\{i}_{season}.json') 

        with open(filename , 'w') as json_file:
            json.dump(gw, json_file)
            
        gw_data = []
        #create gw data:
        #loop the scrapped players
        for player in players:
            
            player_id = player["id"]
            selected = static_df.id == player_id
            
            if static_df.loc[selected, 'minutes'].values == 0:
                continue

            for history in player["history"]:
                
                if history["round"] == i:
                        
                    fixture = history["fixture"]
                    
                    kick_off = history["kickoff_time"]
                    kickoff_timestamp = datetime.fromisoformat(kick_off.replace('Z', '+00:00')).astimezone(pytz.UTC) 
                    #kickoff_timestamp = kickoff_timestamp.replace(tzinfo=None)    
                    
                    # Convert this datetime to a pandas.Timestamp
                    #kickoff_timestamp = pd.Timestamp(kickoff_timestamp)
                        
                    for g in gw:
                        if g["id"] == fixture:
                            #print(g)
                            team_h_difficulty = g['team_h_difficulty']
                            team_a_difficulty = g['team_a_difficulty']
                    string_opp_team = static["teams"][history["opponent_team"]-1]["short_name"]
                    
                    selected_static = static_df.id == player_id
                    team_num = static_df.loc[selected_static ].team.iloc[0]
                    string_team = static["teams"][team_num-1]["short_name"]
                    
                    #insert data
                    #print('Insert live data for',  kickoff_timestamp, string_team, element["web_name"])
                    
                    element_type = static_df.loc[selected_static ]["element_type"].iloc[0]
                    
                    new_row = {
                            #'index': [season_df.index[-1]+1],
                            'minutes': history["minutes"],          
                            'string_opp_team': string_opp_team,
                            'transfers_in': history["transfers_in"],    # Replace with actual value
                            'transfers_out': history["transfers_out"],    # Replace with actual value
                            'ict_index': history["ict_index"],       # Replace with actual value
                            'influence': history["influence"],       # Replace with actual value
                            'threat': history["threat"],          # Replace with actual value
                            'creativity': history["creativity"],      # Replace with actual value
                            'bps': history["bps"],   
                            'element': history["element"],   
                            'fixture': fixture,       
                            'total_points': history["total_points"],      
                            'round': history["round"], 
                            'was_home': history["was_home"], 
                            'kickoff_time': kickoff_timestamp,
                            #'xP': np.nan, 
                            'expected_goals': history["expected_goals"], 
                            'expected_assists': history["expected_assists"], 
                            #'expected_goal_involvements': history["expected_goal_involvements"], 
                            'expected_goals_conceded': history["expected_goals_conceded"], 
                            #'points_per_game': static_df.loc[selected_static]["points_per_game"].iloc[0], 
                            #'points_per_played_game': np.nan, 
                            'team_a_difficulty': team_a_difficulty, 
                            'team_h_difficulty': team_h_difficulty, 
                            'first_name': static_df.loc[selected_static]["first_name"].iloc[0],  
                            'second_name': static_df.loc[selected_static]["second_name"].iloc[0],
                            'web_name': static_df.loc[selected_static]["web_name"].iloc[0],
                            'string_team': string_team,
                            'season': season,
                            'name': static_df.loc[selected_static ]["first_name"].iloc[0] + ' ' + static_df.loc[selected_static ]["second_name"].iloc[0],
                            'clearances_blocks_interceptions': history['clearances_blocks_interceptions'],
                            'recoveries': history['recoveries'],
                            'tackles': history['tackles'],
                            'saves': history["saves"],
                        }
                    
                    gw_data.append(new_row)
        if gw_data:  
            gw_df = pd.DataFrame(gw_data)
            filename = os.path.join(directories, f'{season}\\gws\\gw{i}.json')
            gw_df.to_json(filename)
                    
            
            
            
season_filename = os.path.join(directories, 'all_historical_data.csv')
if build_from_scratch:
    
    season_dfs = [] 
    
else:
    season_dfs = [pd.read_csv(season_filename)]
        
        
#get each previous season
for folder in folders:
    
    #get data from vastaav
    directory = os.path.join(directories, folder)
    fixture_csv = os.path.join(directory, 'fixtures.csv')
    gws_data = os.path.join(directory, 'gws')
    team_path = os.path.join(directory, "teams.csv")

    #if os.path.isfile(fixture_data_fbref) and  os.path.isdir(gws_data):
    if os.path.isdir(gws_data):

        #check that it is not a file
        if folder[-4] != '.':

            print('\n', folder)   
            
            if folder in ['2016-17', '2017-18', '2018-19', '2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25']:
                

                #I have scrapped data from these folders
                season_data = pd.read_csv(directory + '\\fbref/' + folder[:-2] + '20' + folder[-2:] + '_player_data.csv')
                fixture_data_fbref = pd.read_csv(directory + '\\fbref/'  + folder[:-2] + '20' + folder[-2:] + '_fixture_data.csv')
                
                #correct assign  game_id. Assume they are ordered
                for id, ind in enumerate(np.unique(fixture_data_fbref.game_id)):
                    selected_id = fixture_data_fbref.game_id == ind
                    fixture_data_fbref.loc[selected_id, 'game_id'] = id
                
                #fixture_data_fbref.loc[selected_id, 'fantasy_id'] = None
                
                fixture_data_fbref['kickoff_time'] = pd.to_datetime(fixture_data_fbref['Date'] + ' ' + fixture_data_fbref['Time'])
                   
                season_data = pd.merge(season_data, fixture_data_fbref.loc[:, ['Wk', 'game_id', 'kickoff_time']], on='game_id', how='left')
                season_data.rename(columns={'Wk': 'gameweek'}, inplace=True)
                
                #those that has changed fbref names               
                selected = season_data.Player == 'Andrew Robertson'
                season_data.loc[selected, 'Player'] = 'Andy Robertson'
                
                fbref_names = season_data.Player.to_list()
            
                print('Season_data range from', min(season_data.gameweek), max(season_data.gameweek))
            else:
                
                manual_player_data = pd.read_csv(directory + '\\fbref\\' + folder[:-2] + '20' + folder[-2:] +  '_manually_scrapped_players.csv', sep=';', header=[0])
                fbref_names = manual_player_data.Player.to_list()

            #get id so it can be matched with position
            try: 
                player_path = directory + f'/static_{folder}.json'
                with open(player_path, 'r') as json_file:
                    static_data = json.load(json_file)  # Load the data from the file
                
                # Convert the loaded data to a DataFrame
                df_player = pd.DataFrame(static_data["elements"])
                
                string_names = np.array([t["short_name"] for t in static_data["teams"]])
                
                is_json_file = True
                is_json_gw_file = True
            
            except:
                player_path = directory + '/players_raw.csv'
                df_player = pd.read_csv(player_path)
                
                #insert string for team
                df_teams = pd.read_csv(team_path)
                
                string_names = df_teams["short_name"].values
                
                is_json_file = False
                is_json_gw_file = False
            
            
            if not (folder == '2016-17' or folder == '2017-18'):
                #we need to get dfficulties in and string team!
                if not is_json_file:
                    #get fixture difficulty difference for each datapoint
                    fixture_data_fantasy = pd.read_csv(fixture_csv)
                        
                    fixture_data_fantasy = fixture_data_fantasy.rename(columns={"id": "fixture"}) 
                else:
                    #load below every gameweek
                    fixture_data_fantasy  = pd.DataFrame()

            #rename befor merge
            df_player = df_player.rename(columns={"id": "element"}) 
            #remove players that haven't played
            df_player = df_player.rename(columns={"minutes": "season_minutes"})  
            df_player["string_team"] = string_names[df_player["team"]-1] 
            
            

            dfs_gw = []
            
            #gw 7 of 2022 is empty
            
            updated_player_names = {}
            
            

            #open each gw and get data for players
            for gw_csv in os.listdir(directory + '/gws'):
                if gw_csv[0] == 'g':

                    gw_path = directory + '/gws' + '/' + gw_csv

                    if not is_json_gw_file:
                        if folder == '2018-19' or folder == '2016-17' or folder == '2017-18':
                            gw = pd.read_csv(gw_path, encoding='latin1')
                        else:
                            gw = pd.read_csv(gw_path)   
                        
                    else:
                        try:
                            gw = pd.read_json(gw_path)
                        except:
                            gw = pd.read_csv(gw_path)  
                            is_json_gw_file = False                        
                        
                    
                        
                    #skip if any of the fixtures are in the seasons df
                    if not build_from_scratch:
                        #empty corone disrupts stuff
                        if len(gw) > 0:
                            if sum((season_dfs[0].season == folder) & (season_dfs[0].fixture == gw.loc[0, 'fixture'])) > 0:
                                continue
                            
                            
                            
                    gw_num = int(re.findall(r'\d+', gw_csv)[0])
                    
                    if not (folder == '2016-17' or folder == '2017-18'):
                        #we need to get dfficulties in and string team!
                        if is_json_file:
                            filename = directories + fr'\\{folder}\fixtures\{gw_num}_{folder}.json'
                            with open(filename, 'r') as json_file:
                                fixture_json = json.load(json_file)  # Load the data from the file
                            fixture_data_gw = pd.DataFrame(fixture_json)
                            
                            fixture_data_gw = fixture_data_gw.rename(columns={"id": "fixture"}) 
                                
                            fixture_data_fantasy = pd.concat((fixture_data_fantasy, fixture_data_gw))
                    
                    #allocate rows
                    if folder in ['2016-17', '2017-18', '2018-19', '2019-20', '2020-21', '2021-22']:
                        gw['expected_goals'] = np.nan
                        gw['expected_assists'] = np.nan
                        gw['expected_goals_conceded'] = np.nan
                    
                    #gw['expected_goal_assists'] = np.nan
                    
                    #gw['SoT'] = np.nan
                    
                      
                    gw = pd.merge(gw, df_player.loc[:, ['season_minutes', 'element', 'element_type']], on='element')
                    gw = gw.loc[gw.season_minutes > 0].reset_index(drop=True)
                    
                    #add cbirts to those where we do not have fantasy statistics
                    if folder in ['2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25']:  
                        #enter later from fbfref
                        gw['defcon'] = np.nan

                        
                        
                    else:
                            
                        gw['defcon'] = 0
                        
                        defenders = gw.element_type == 2
                        gw.loc[defenders, 'defcon'] = gw.loc[defenders, ['clearances_blocks_interceptions', 'tackles']].sum(axis=1)

                        attackers = (gw.element_type == 3) | (gw.element_type == 4)                    
                        gw.loc[attackers, 'defcon'] = gw.loc[attackers, ['clearances_blocks_interceptions', 'tackles', 'recoveries']].sum(axis=1)
                        
                        gk = (gw.element_type == 1)          
                        gw.loc[gk, 'defcon'] = gw.loc[gk, 'saves']
                         
                        if folder in ['2016-17', '2017-18', '2018-19', '2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25']:
                        
                          add_points =  (gw.loc[defenders, 'defcon'] >= 10) * 2
                          gw.loc[defenders, 'total_points'] += add_points
                          
                          add_points =  (gw.loc[attackers, 'defcon'] >= 12) * 2
                          gw.loc[attackers, 'total_points'] += add_points
                        
                    
                    #manually change some names:
                    #if multiple fantasy version over the years, duplicate and put the current one first
                    fantasy_manual_names = ['Juan Angulo', 'Allan Andrade Elias', 'José María Andrés Baixauli', 'Mohamed Belloumi', 'Andrew Robertson', 'Emersonn Correia da Silva', 'João Pedro Loureiro da Costa', 'António João Pereira de Albuquerque Tavares da Silva', 'Felipe Rodrigues da Silva', 'Mike Trésor Ndayishimiye', 'Alysson Edward Franco da Rocha dos Santos', 'João Victor de Souza Menezes', 'Rayan Vitor Simplício Rocha', 'Pedro Cardoso de Lima', 'Pablo Felipe Pereira de Jesus', 'John Victor Maciel Furtado', 'Lucas Pires Silva', 'Jair Paula da Cunha Filho', 'Yéremy Pino Santos', 'Manuel Ugarte Ribeiro', 'Sávio Moreira de Oliveira', 'Kevin Santos Lopes de Macedo', 'Mateus Fernandes', 'Mateus Gonçalo Espanha Fernandes', 'Nico González Iglesias', 'Marc Guiu Paz', 'Marcus Oliveira Alencar', "Rodrigo 'Rodri' Hernandez Cascante", 'Rodrigo Moreno', 'Josh Sims', 'Bernardo Mota Veiga de Carvalho e Silva', 'Andrey Nascimento dos Santos', 'Alisson Becker', 'João Maria Lobo Alves Palhares Costa Palhinha Gonçalves', 'Igor Jesus Maciel da Cruz', 'João Pedro Ferreira da Silva', 'Murillo Costa dos Santos', 'Matheus Santos Carneiro da Cunha', 'Rúben dos Santos Gato Alves Dias', 'Estêvão Almeida de Oliveira Gonçalves', "Rodrigo 'Rodri' Hernandez", 'Vitor de Oliveira Nunes dos Reis', 'Welington Damascena Santos', 'André Trindade da Costa Neto', 'Francisco Evanilson de Lima Barbosa', 'João Pedro Ferreira Silva', 'Igor Thiago Nascimento Rodrigues', "Sávio 'Savinho' Moreira de Oliveira", 'Norberto Bercique Gomes Betuncal', 'Anssumane Fati Vieira', 'Victor da Silva', 'Manuel Benson Hedilazio', 'Igor Julio dos Santos de Paulo', 'Murillo Santiago Costa dos Santos', 'Felipe Augusto de Almeida Monteiro', 'Mateus Cardoso Lemos Martins', 'Joao Gomes', 'João Victor Gomes da Silva', 'Danilo dos Santos de Oliveira', 'Alexandre Moreno Lopera', 'Carlos Ribeiro Dias', 'Matheus Santos Carneiro Da Cunha', 'Renan Augusto Lodi dos Santos', 'Lyanco Silveira Neves Vojnovic', 'Willian Borges da Silva', 'Carlos Henrique Casimiro', 'Norberto Murara Neto', 'Antony Matheus dos Santos', 'Lucas Tolentino Coelho de Lima', 'Diogo Teixeira da Silva','Fábio Freitas Gouveia Carvalho', 'Emerson Leite de Souza Junior', 'Bernardo Veiga de Carvalho e Silva', 'Francisco Jorge Tomás Oliveira', 'Samir Caetano de Souza Santos', 'Lyanco Evangelista Silveira Neves Vojnovic', 'Emerson Aparecido Leite de Souza Junior', 'Juan Camilo Hernández Suárez', 'José Malheiro de Sá', 'Francisco Machado Mota de Castro Trincão', 'Francisco Casilla Cortés', 'Rúben Santos Gato Alves Dias', 'Raphael Dias Belloli', 'Vitor Ferreira', 'Semi Ajayi', 'Oluwasemilogo Adesewo Ibidapo Ajayi', 'Ivan Ricardo Neves Abreu Cavaleiro', 'Hélder Wander Sousa de Azevedo e Costa', 'Allan Marques Loureiro', 'Bruno André Cavaco Jordao', 'João Pedro Junqueira de Jesus', 'Borja González Tomás', 'José Reina', 'Roberto Jimenez Gago', 'José Ángel Esmorís Tasende', 'Rodrigo Hernandez', 'Mahmoud Ahmed Ibrahim Hassan', 'José Ignacio Peleteiro Romallo', 'Joelinton Cássio Apolinário de Lira', 'Alexandre Nascimento Costa Silva', 'Fabio Henrique Tavares', 'Bernard Anício Caldeira Duarte', 'André Filipe Tavares Gomes', 'André Filipe Tavares', 'Rúben Gonçalo Silva Nascimento Vinagre', 'Rúben Diogo da Silva Neves', 'Rui Pedro dos Santos Patrício', 'João Filipe Iria Santos Moutinho', 'Jorge Luiz Frello Filho', 'Frederico Rodrigues de Paula Santos', 'Fabricio Agosto Ramírez', 'Bonatini Lohner Maia Bonatini', 'Bernardo Fernandes da Silva Junior', 'Alisson Ramses Becker', 'Olayinka Fredrick Oladotun Ladapo', 'Lucas Rodrigues Moura da Silva', 'João Mário Naval Costa Eduardo', 'Adrien Sebastian Perruchet Silva', 'Danilo Luiz da Silva', 'Jesé Rodríguez Ruiz', 'Jose Luis Mato Sanmartín', 'Ederson Santana de Moraes', 'Bruno Saltor Grau', 'Bernardo Mota Veiga de Carvalho e Silva', 'Robert Kenedy Nunes do Nascimento', 'Gabriel Armando de Abreu', 'Fabio Pereira da Silva', 'Fernando Francisco Reges', 'David Luiz Moreira Marinho', 'Willian Borges Da Silva', 'Pedro Rodríguez Ledesma', 'Oscar dos Santos Emboaba Junior', 'Manuel Agudo Durán', 'Fernando Luiz Rosa', 'Adrián San Miguel del Castillo']
                    fbref_manual_names = ['Juan Riquelme Angulo', 'Allan', 'Chema', 'Bachir Belloumi', 'Andy Robertson', 'Emersonn', 'Costinha', 'António Silva', 'Morato', 'Mike Trésor', 'Alysson', 'Souza', 'Rayan', 'Pedro Lima', 'Pablo', 'John', 'Lucas', 'Jair', 'Yéremy Pino', 'Manuel Ugarte', 'Sávio', 'Kevin', 'Mateus Fernandes', 'Mateus Fernandes', 'Nicolás González', 'Marc Guiu', 'Marquinhos', 'Rodri', 'Rodrigo', 'Josh Sims', 'Bernardo Silva', 'Andrey Santos', 'Alisson', 'João Palhinha', 'Igor Jesus', 'Jota Silva', 'Murillo', 'Matheus Cunha', 'Rúben Dias', 'Estêvão Willian', 'Rodri', 'Vitor Reis', 'Welington', 'André', 'Evanilson', 'Jota Silva', 'Igor Thiago', 'Sávio', 'Beto', 'Ansu Fati', 'Vitinho', 'Benson Manuel', 'Igor', 'Murillo', 'Felipe', 'Tetê', 'João Gomes', 'João Gomes', 'Danilo', 'Álex Moreno', 'Cafú', 'Matheus Cunha', 'Renan Lodi', 'Lyanco', 'Willian', 'Casemiro', 'Neto', 'Antony', 'Lucas Paquetá', 'Diogo Jota', 'Fabio Carvalho', 'Emerson', 'Bernardo Silva', 'Chiquinho', 'Samir Santos', 'Lyanco', 'Emerson', 'Cucho', 'José Sá', 'Francisco Trincão', 'Kiko Casilla', 'Rúben Dias', 'Raphinha', 'Vitinha', 'Semi Ajayi', 'Semi Ajayi', 'Ivan Cavaleiro', 'Hélder Costa', 'Allan', 'Bruno Jordão', 'João Pedro', 'Borja Bastón', 'Pepe Reina', 'Roberto', 'Angeliño', 'Rodri', 'Trézéguet', 'Jota', 'Joelinton', 'Xande Silva', 'Fabinho', 'Bernard', 'André Gomes', 'André Gomes', 'Rúben Vinagre', 'Rúben Neves', 'Rui Patrício', 'João Moutinho', 'Jorginho', 'Fred', 'Fabricio', 'Léo Bonatini', 'Bernardo', 'Alisson', 'Freddie Ladapo', 'Lucas Moura', 'João Mário', 'Adrien Silva', 'Danilo', 'Jesé', 'Joselu', 'Ederson', 'Bruno', 'Bernardo Silva', 'Kenedy', 'Gabriel Paulista', 'Fábio', 'Fernando', 'David Luiz', 'Willian', 'Pedro', 'Oscar', 'Nolito', 'Fernandinho', 'Adrián']
                     
                    
                    #covid weeks
                    if gw_num > 38:
                        gw_num = gw_num - 9
                        
    
                                  
                    for el in gw.iterrows():
                        
                        # if 'Mohamed-Ali Cho' in  el[1]['name']:
                            
                        #     a=jdjhdhd
                        #     print(el[0], el[1].element, el[1]['name'])
                            
                            
                        element = el[1].element
                        el_selected =  df_player.element == element
                        
                        #skip if haven't played for the whole season
                        # if df_player.loc[el_selected, 'season_minutes'].iloc[0] == 0:
                        #     continue
                        
                        name_string = clean_string(el[1]['name']) 
                        
                        if name_string in updated_player_names:
                            closest_match = [updated_player_names[name_string]]
                            #print('Previous matching')
                        
                        elif name_string in fantasy_manual_names:
                            #print('List matching')
                            
                            index = fantasy_manual_names.index(name_string)                        
                            closest_match = [fbref_manual_names[index]]
                            
                            updated_player_names[name_string] = closest_match[0]
                            #print('Manual matching')
                        else:
                            
                            results = [sequence_matcher_similarity(prev_name, name_string) for prev_name in fbref_names]
                            max_val = -1
                            for ind, k in enumerate(results):
                                if k[0] > max_val:
                                    max_val =  k[0]
                                    max_ind = ind
                            
                            if max_val > 0.77:
                                closest_match = [fbref_names[max_ind]]
                                #('Seq matching')
                            else:
                                closest_match = difflib.get_close_matches(name_string, fbref_names, n=1)
                                
                            #avoid mixup of historical players
                            if folder in ['2016-17', '2017-18', '2018-19', '2019-20', '2020-21', '2021-22']:
                                if closest_match[0] == 'Joshua King':
                                    selected =  season_data.Player == 'Joshua King'
                                    
                                    season_data.loc[selected, 'Player'] = 'XXJoshua King OldXX'
                                    fbref_names[max_ind] = 'XXJoshua King OldXX'
                                    closest_match = ['XXJoshua King OldXX']
                                    
                            if folder in ['2020-21', '2021-22', '2022-23']:
                                if closest_match[0] == 'Allan':
                                    selected =  season_data.Player == 'Allan'
                                    
                                    season_data.loc[selected, 'Player'] = 'XXAllan OldXX'
                                    fbref_names[max_ind] = 'XXAllan OldXX'
                                    closest_match = ['XXAllan OldXX']
                                    
                            #player_name change DURING season
                            
                            # if closest_match[0] == 'Mohamed Ali Cho' and not name_string == 'Mohamed-Ali Cho':
                            #     a = fjhkfhf
                            #     print(name_string)

                                
                            if not closest_match:
                                if el[1].minutes > 0:
                                    print('No player matched in fbref', el[1]['name'], name_string)  
                                    a = hhdhdh
                                continue
                                
                            # if not closest_match:
                            #     closest_match = [name_string]
                            #     print('No matches for', name_string)
                            
                            updated_player_names[name_string] = closest_match[0]
                            
                            #print('Automatic matching')
                        
                        #if the name is in the fbref liist
                        #keep this before inventing new names.
                        num_player_selected = fbref_names.count(closest_match[0])
                        
                        if num_player_selected == 0 and el[1].minutes > 0:

                            print('Player played, but not matched', el[0], el[1]['name'], closest_match)
                            a = hfhhfhf
                            continue                 
                            
                        #use names from fbref. same name across seasons
                        gw.loc[el[0], 'name'] = closest_match[0]
    
                        if el[1].minutes == 0:
                            continue                             
                        
                        #for fbref statistics we need to identify the correct match
                        #for 2016-18 we don't have any fbref statistics. for 2025 and after we don't have fbref
                        if folder in ['2017-18', '2018-19', '2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25']:
                            
                            #gameweek doesn't work for double rounds. use date instead
                            utc_time = pd.to_datetime(el[1].kickoff_time)   
                            try:
                                london_time = utc_time.tz_convert('Europe/London')
                            except: 
                                london_time = utc_time + pd.Timedelta(hours=1)
                            
                            player_selected = season_data.Player == closest_match[0]
                                
                            #find_minimum time
                            player_data = season_data[player_selected]
    
                            # Calculate the absolute time differences for that player
                            time_differences = (player_data['kickoff_time'] - london_time.tz_localize(None)).abs()
                            
                            # Find the index of the minimum difference
                            closest_index = time_differences.idxmin()
                            
                            # Create a boolean index for the whole original DataFrame
                            fbref_selected  = (player_selected) & (season_data['kickoff_time'] == season_data.loc[closest_index, 'kickoff_time'])
                            
                            
                            if min(time_differences) >  pd.Timedelta(minutes=30):
                                print('Time difference is', min(time_differences), el[0], gw.loc[el[0], 'name'], name_string)
                            
                            if sum(fbref_selected) == 0:
                                print('No fbref games for player', name_string)
                                continue
                            # #also use kickofftime to acocmodate multiple matches
                            # if sum(fbref_selected) > 1:
                            #     utc_time = pd.to_datetime(el[1].kickoff_time)   
                            #     london_time = utc_time.tz_convert('Europe/London')
                            #     fbref_selected = (season_data.kickoff_time == london_time.tz_localize(None)) & (season_data.gameweek == gw_num) & (season_data.Player.values == closest_match)
                                
                            #check if there are two. then merge
                            elif sum(fbref_selected)  > 1:
                               
                                indices = season_data[fbref_selected].index
                                
                                print('Duplicate recordings for', name_string, indices, 'Merge!')
                                
                                
                                season_data.iloc[indices[0]] = season_data.iloc[indices[0]].fillna(season_data.iloc[indices[1]])
                                season_data.iloc[indices[1]] = season_data.iloc[indices[1]].fillna(season_data.iloc[indices[0]])
                                
                                if season_data.iloc[indices[0]].Min > season_data.iloc[indices[1]].Min:
                                    fbref_selected = season_data.index == indices[0]
                                else:
                                    fbref_selected = season_data.index == indices[1]
    
                    
                            #add cbirt points and cbirt data to previous seasons                            
                            
                            
                            
                            if folder in ['2019-20', '2020-21', '2021-22', '2022-23', '2023-24', '2024-25']:
                                
                                #find position
                                position = df_player.loc[el_selected].element_type.iloc[0]
                                
                                #defender
                                if position == 2:
                                    cbirt = season_data.loc[fbref_selected, ['Clr', 'Blocks',
                                    'Int', 'Tkl']].sum(axis=1).iloc[0]
                                    
                                    #error in data file :(
                                    # if cbirt > 23:
                                    #     cbirt = season_data.loc[fbref_selected, ['Blocks',
                                    #     'Int', 'Tkl']].sum(axis=1).iloc[0] /3*4
                                        
                                    
                                    if cbirt >= 10:
                                        gw.loc[el[0], 'total_points'] += 2
                                               
                                elif not position == 1:
                                    cbirt = season_data.loc[fbref_selected, ['Clr', 'Blocks',
                                    'Int', 'Tkl', 'Recov']].sum(axis=1).iloc[0]
                                    
                                    #error in data file :(
                                    # if cbirt > 23:
                                    #     cbirt = season_data.loc[fbref_selected, ['Blocks',
                                    #     'Int', 'Tkl']].sum(axis=1).iloc[0]/3*5
                                    
                                    if cbirt >= 12:
                                        gw.loc[el[0], 'total_points'] += 2
                                        
                                else: #keeper
                                    cbirt = season_data.loc[fbref_selected, ['Saves']].sum(axis=1).iloc[0]
                                    
                                #add defcon to the stats
                                gw.loc[el[0], 'defcon'] = cbirt.copy()   
                                    
                            #from fbref
                            if folder in ['2017-18', '2018-19', '2019-20', '2020-21', '2021-22']:
                                xG = season_data.loc[fbref_selected, 'xG'].iloc[0]
                                xA = season_data.loc[fbref_selected, 'xA'].iloc[0]
                                xGC = season_data.loc[fbref_selected, 'xGC'].iloc[0]
                                
                                gw.loc[el[0], 'expected_goals'] = xG.copy()
                                #gw.loc[el[0], 'expected_goal_assists'] = season_data.loc[fbref_selected, 'xAG'].iloc[0]
                                gw.loc[el[0], 'expected_assists'] = xA.copy()
                            
                                #insert xGI
                                #the season data is only correct for players who played 90 min
                                if gw.loc[el[0]].minutes == 90:
                                    gw.loc[el[0], 'expected_goals_conceded']  = xGC.copy()
                            
                            #mulig denne kan gå ut hvis ikke i fantasy
                            #gw.loc[el[0], 'SoT'] = season_data.loc[fbref_selected, 'SoT'].iloc[0]
                        
                        
                    #check
                    # Check values
                    names, num_names = np.unique(gw['name'], return_counts=True)
                    
                    # Create a mask for game weeks with more than 1 entry
                    mask = num_names > 1
                    selected_names = names[mask]
                    selected_counts = num_names[mask]
                    
                    #double check there is a double fixture
                    for name, n in zip(selected_names, selected_counts):
                        
                        # Check if there are double game weeks
                        duplicate_players = gw.loc[gw['name'] == name, 'element']
                        
                        if len(np.unique(duplicate_players)) != 1:
                            print('Check double gameweek for', name, n,  duplicate_players.to_list())    
                            a = hfhfhfhh

                    
                        # # Extract all involved teams in one go using merge
                        # involved_fixtures = fixture_data_fantasy[fixture_data_fantasy['fixture'].isin(duplicate_fixtures)]
                        
                        # # Ensure there is only one unique team involved
                        # unique_teams = np.unique(involved_fixtures['team_h'].to_list() + involved_fixtures['team_a'].to_list())
                    
                        # if len(unique_teams) != 1 + n:
                        #     print(name, n, unique_teams)
                        
                    #remove assistant manager
                    if 'position' in gw.keys():
                        gw = gw.loc[gw['position'] != 'AM']
                    
                    sum_transfers = sum(gw.transfers_in) +  sum(np.abs(gw.transfers_out))
                    
                    if sum_transfers == 0:
                        print(gw_csv, 'no transfers')
                    
                    #turn to percentage of all transfers
                    if sum_transfers == 0:
                        gw[['transfers_in', 'transfers_out']] = np.nan
                    else:
                        gw[['transfers_in', 'transfers_out']] = gw[['transfers_in', 'transfers_out']]/sum_transfers
                        
                    # selected = gw.name == 'Patrick_van Aanholt'
                    # if (sum(selected)) > 0:
                    #     if gw[selected].opponent_team.values[0] == 4:
                    #         print(gw_csv)

                    if gw.shape[0] == 0:
                        print(gw_csv, 'is empty')
                    else:
                        print(gw_csv, 'added')
                        dfs_gw.append(gw)
                        #print('Number of gw player games:', len(gw))
                        

            
            if dfs_gw:
                    
                #FINISHED LOOPING GAMEWWEKS
                df_gw = pd.concat(dfs_gw)
            
    
                df_gw['kickoff_time'] =  pd.to_datetime(df_gw['kickoff_time'], format='%Y-%m-%dT%H:%M:%SZ')
                df_gw = df_gw.sort_values(by='kickoff_time')
    
                df_gw.reset_index(inplace=True)
    
    
                #variables I calculate myself
                if not is_json_gw_file:
                    df_gw['string_opp_team'] = None
                 
                df_gw['points_per_game'] = np.nan       
                df_gw['points_per_played_game'] = np.nan
    
                # Calculate values on my own
                for player in df_gw['element'].unique():
    
                    selected_ind = df_gw['element'] == player
                    player_df = df_gw[selected_ind]
                    player_df.set_index('kickoff_time', inplace=True)
                    
                    
                    opp_team = []
                    
                    if not is_json_gw_file:
                        for team in player_df['opponent_team'].astype(int).values-1:
                            opp_team.append(string_names[team])
                    
                            
                        # own_team = []
                        # for fix in player_df['fixture'].astype(int).values:
                        #     sel_fix = fixture_data_fantasy.fixture == fix
                        #     if was_home:                      
                        #         own_team.append(fixture_data_fantasy[sel_fix].team_h.values[0]-1)
                        #     else:
                        #         own_team.append(fixture_data_fantasy[sel_fix].team_a.values[0]-1)
        
                        df_gw.loc[selected_ind, 'string_opp_team'] = opp_team.copy() 
                        #df_gw.loc[selected_ind, 'string_team'] = own_team.copy() 

                    #points_per_game and points_per_played_game are calculated for the whole
                    #dataset after all seasons are concatenated (see below)
        
                    
                    
                season_df = df_gw[['name', 'minutes', 'string_opp_team', 'transfers_in', 'transfers_out', 'ict_index', 'influence', 'threat', 'creativity', 'bps', 'element', 'fixture', 'total_points', 'round', 'was_home', 'kickoff_time', 'expected_goals', 'expected_assists', 'expected_goals_conceded', 'defcon', 'points_per_game', 'points_per_played_game']]# 'SoT', 'expected_goal_assists' #, 'own_team_points', 'own_wins', 'own_element_points']]
                
                if  folder == '2016-17' or folder == '2017-18':
                    season_df[["team_a_difficulty", "team_h_difficulty"]] = np.nan
                else:
                    season_df = pd.merge(season_df, fixture_data_fantasy[["team_a_difficulty", "team_h_difficulty", "fixture"]], on='fixture')
        
                season_df = pd.merge(season_df, df_player[["element_type", "web_name", "string_team", "element"]], on="element")
    
                season_df["season"] = folder
                
                # for (ind, f) in np.unique(season_df['fixture']):
                #     selected_f = season_df['fixture'] == f
                    
                
                # #apply correct club for those who has transferred
                #season_df = season_df.groupby(['fixture', 'string_opp_team'], group_keys=False).apply(correct_string_team)
                season_df = ( season_df.groupby(['fixture', 'string_opp_team'], as_index=False, group_keys=False).apply(correct_string_team, include_groups=False))
                
                # def get_majority(series):
                #     return series.mode()[0]  # mode() returns the most common value
                #df['string_team'] = season_df.groupby(['fixture', 'string_opp_team'])['string_team'].transform(get_majority)
                print('Number of player games', len(season_df))
    
    
                season_dfs.append(season_df)
                
season_df = pd.concat(season_dfs)
season_df = season_df.reset_index(drop=True)

#turn to datetime
season_df['kickoff_time'] = pd.to_datetime(season_df['kickoff_time'])

#calculate points_per_game and points_per_played_game on all data.
#when build_from_scratch is False, df_gw only contains the new gameweeks, so these
#have to be calculated after the old and new data are concatenated
season_df = season_df.sort_values(by='kickoff_time', kind='stable')
player_groups = [season_df['season'], season_df['element']]

#points per game: cumulative points (including this match) divided by round
season_df['points_per_game'] = season_df['total_points'].groupby(player_groups).cumsum() / season_df['round']

#points per played game: mean points in previous matches with at least 60 minutes. 0 if none
played_60 = season_df['minutes'] >= 60
points_60 = season_df['total_points'].where(played_60, 0)
previous_points_60 = points_60.groupby(player_groups).cumsum() - points_60
previous_games_60 = played_60.astype(int).groupby(player_groups).cumsum() - played_60.astype(int)
season_df['points_per_played_game'] = (previous_points_60 / previous_games_60.where(previous_games_60 > 0)).fillna(0)

season_df = season_df.sort_index()

season_df.to_csv(season_filename, index=False)  # Set index=False to not include row indices

season_df['transfers_in'] = season_df['transfers_in'].astype(float)
season_df['transfers_out'] = season_df['transfers_out'].astype(float)
season_df['points_per_game'] = season_df['points_per_game'].astype(float)


#season_df['names'] = season_df['first_name'] + ' ' + season_df['second_name']



#Remove players who has not played more than 60min



#insert current fantasy names in names.
with open(static_path, 'r') as json_file:
    static = json.load(json_file)  # Load the data from the file
    
    
   
static_df = pd.DataFrame(static['elements'])
fantasy_names = static_df.first_name + ' ' + static_df.second_name
selected_season = season_df.season == season
matched_inds = []


#these are the fbref names
for name_string in np.unique(season_df.loc[selected_season, 'name']):   
    
    #get the fantasy name
    if name_string in fbref_manual_names:
        name_selected = [k == name_string for k in fbref_manual_names]
        manual_ind =  np.where(name_selected)[0][0]
        closest_match = [fantasy_manual_names[manual_ind]]
    else:                           
        results = [sequence_matcher_similarity(fantasy_name, name_string) for fantasy_name in fantasy_names.values]
        max_val = -1
        for ind, k in enumerate(results):
            if k[0] > max_val:
                max_val =  k[0]
                max_ind = ind
        
        if max_val > 0.77:
            closest_match = [fantasy_names.values[max_ind]]
        else:
            closest_match = difflib.get_close_matches(name_string, fantasy_names.values, n=1)
            
    selected = season_df.name == name_string
    if not name_string == closest_match[0]:
        
        print(name_string, ' - ', closest_match[0], sum(selected))
        
        season_df.loc[selected, 'name'] = closest_match[0]
        

    
    if sum(selected) == 0:
        print('No matches for', name_string)
        continue
    

    # if closest_match == ['Jair Paula da Cunha Filho']:
    #     print(name_string, closest_match, ['Jair Paula da Cunha Filho'])

        
    matched_ind = np.where(closest_match[0] == fantasy_names.values)[0][0]        
        
    if matched_ind in matched_inds:
        print('Double matched for', name_string, closest_match)
    
    
        
        
        
    matched_inds.append(matched_ind)

season_df = season_df.reset_index(drop=True)

temp_season = pd.DataFrame(index=season_df.index, columns=['own_team_points', 'own_element_points'])

#turn to datetime
season_df['kickoff_time'] = pd.to_datetime(season_df['kickoff_time'])

#add info about wins, team points, and element points
for team in np.unique(season_df.string_team):
    
    team_df = season_df.loc[season_df.string_team == team]
    
    for match_time in np.unique(team_df.kickoff_time):
        
        match_df = team_df.loc[team_df.kickoff_time == match_time]
        
        temp_season.loc[match_df.index, "own_team_points"] = np.sum(match_df.total_points)       
        
        for element in range(1,5):
            element_point_df = match_df.loc[(match_df.element_type == element) & (match_df.minutes > 60)]
            element_df = match_df.loc[(match_df.element_type == element)]
            temp_season.loc[element_df.index, 'own_element_points'] = np.mean(element_point_df.total_points)
            
season_df = pd.concat([season_df, temp_season], axis=1)


#calculate difficulties
home_diff = season_df["team_h_difficulty"].copy()
away_diff = season_df["team_a_difficulty"].copy()

difficulty_diff = (home_diff - away_diff)

season_df['difficulty'] = difficulty_diff

home = season_df['was_home'] == 1
season_df.loc[home, 'difficulty'] = -season_df.loc[home, 'difficulty']

#for all away matches
season_df['own_difficulty'] = season_df["team_a_difficulty"].copy()
season_df['opp_difficulty'] = season_df["team_h_difficulty"].copy()
#correct home matches
season_df.loc[home, 'own_difficulty'] = season_df.loc[home, "team_h_difficulty"]
season_df.loc[home, 'opp_difficulty'] = season_df.loc[home, "team_a_difficulty"]

# #how variables are included
# #always included. also for current weak
# dynamic_features = ['string_opp_team', 'was_home', 'own_difficulty']#, 'difficulty']

# #features that I don't have access to in advance.
# #included for all windows, but not current
# temporal_features = []
# #included once
# temporal_single_features = ['points_per_played_game']
# #total_points, minutes, kickoff time not for prediction
# #included once
# fixed_features = ['total_points', 'minutes', 'kickoff_time', 'string_team', 'names']


#initiate train dataframe
# Reorder the DataFrame based on the 'date' column
season_df = season_df.sort_values(by='kickoff_time')

#ALL VARIABLES:
#how variables are includedvariables
#always included. also for current weak
dynamic_features = ['string_opp_team', 'transfers_in', 'transfers_out',
        'was_home', 'own_difficulty', 'opp_difficulty']#, 'difficulty']

#features that I don't have access to in advance.
#included for all windows, but not current
temporal_features = ['minutes', 'ict_index', 'influence', 'threat', 'creativity', 'bps',
        'total_points', 'expected_goals', 'expected_assists',
        'expected_goals_conceded', 'own_team_points', 'own_element_points','defcon']#, 'opp_element_points']#, 'opp_team_points']
#included once
temporal_single_features = ['points_per_game', 'points_per_played_game']
#total_points, minutes, kickoff time not for prediction
#included once
#round is not used as a feature, but defines the gameweeks in the loss of the element and all models
fixed_features = ['kickoff_time', 'element_type', 'string_team', 'season', 'name', 'round']

#categories for dtype
categorical_variables = ['element_type', 'string_team', 'season', 'name']
season_df[categorical_variables] = season_df[categorical_variables].astype('category')


#add nan categories
dynamic_categorical_variables = ['string_opp_team', 'own_difficulty',
        'opp_difficulty'] #'difficulty',

season_df[['own_difficulty', 'opp_difficulty', 'difficulty']] = season_df[['own_difficulty', 'opp_difficulty', 'difficulty']].astype('Int64')

int_variables = ['minutes', 'total_points', 'was_home', 'bps', 'own_team_points', 'defcon'] #, 'opp_team_points']
season_df[int_variables] = season_df[int_variables].astype('Int64')

float_variables = ['transfers_in', 'transfers_out', 'threat', 'own_element_points',  'expected_goals', 'expected_assists',
'expected_goals_conceded', 'creativity', 'ict_index', 'influence'] #, 'opp_element_points']
season_df[float_variables] = season_df[float_variables].astype('float')



# If you want to sort the DataFrame in descending order
# df_sorted = df.sort_values(by='date', ascending=False)

train = pd.DataFrame(season_df[fixed_features + temporal_features])
    

#for each week iteration
for k in range(temporal_window):
    print('Window', k)

    temporal_names = [str(k) + s for s in temporal_features]

    # Create an empty DataFrame with the specified columns
    if k==0:
        
        dynamic_names = [s for s in dynamic_features]        
        temporal_single_names = [s for s in temporal_single_features]
        
        col_names = temporal_single_names + dynamic_names + temporal_names 

    else:
        dynamic_names = [str(k-1) + s for s in dynamic_features] 
        
        col_names = dynamic_names + temporal_names

    temp_train = pd.DataFrame(index=train.index, columns=col_names)
    

    for name in season_df.name.unique():
        
        selected_ind = season_df.name == name
        
        if k==0:
            temporal_single_data = season_df.loc[selected_ind, temporal_single_features].shift(k+1)

            temp_train.loc[selected_ind, temporal_single_names] = temporal_single_data.values
            

        temporal_data = season_df.loc[selected_ind, temporal_features].shift(k+1)
        dynamic_data = season_df.loc[selected_ind, dynamic_features].shift(k)
        
        temp_train.loc[selected_ind, dynamic_names] = dynamic_data.values
        temp_train.loc[selected_ind, temporal_names] = temporal_data.values       
        
    #set dtype
    for col in temp_train.columns:

        col_stem = ''.join([char for char in col if not char.isdigit()])

        if col_stem in dynamic_categorical_variables:
            temp_train[col] = temp_train[col].astype('category')
        elif col_stem in int_variables:
            temp_train[col] = temp_train[col].astype('Int64')
        elif col_stem in temporal_features or col_stem in float_variables or col_stem in temporal_single_features:
            temp_train[col] = temp_train[col].astype('float')
        else:
            print('CHECK', col)

    #concatenate
    train = pd.concat([train, temp_train], axis=1)


    # dynamic_cat_names = [str(k) + s for s in dynamic_categorical_variables]
    # #set categories of opponents:
    # train[dynamic_cat_names] = train[dynamic_cat_names].astype('category')

    #get the possible opponents (#in case of new team in the dataset)    
    if k == 0:
        opponent_feature = 'string_opp_team'
        possible_opponents = train[opponent_feature].cat.categories
        opp_cats = CategoricalDtype(categories=possible_opponents, ordered=False)
    else:
        opponent_feature = str(k-1) + 'string_opp_team'
        train[opponent_feature] = train[opponent_feature].astype(opp_cats)
  
#add in data about the opponent   
opponent_point_names = ['opp_team_points'] + [str(k) + 'opp_team_points' for k in range(temporal_window)]  
opponent_element_names = ['opp_element_points'] + [str(k) + 'opp_element_points' for k in range(temporal_window)]  

temp_train = pd.DataFrame(index=train.index, columns=opponent_point_names + opponent_element_names)
     

club_ind = 1
len_clubs = len(season_df.string_opp_team.unique())

for opponent_club in season_df.string_opp_team.unique():
    
    print(opponent_club, club_ind, '/', len_clubs)
    club_ind += 1
    
    #all that played against this club
    opp_selected = season_df.string_opp_team == opponent_club
    
    #loop through all matches of these matches
    for kickoff in np.unique(season_df.loc[opp_selected, 'kickoff_time']):
        
        #find all matches of the opponent before the current match
        opp_match_selected =  opp_selected & (season_df['kickoff_time'] <= kickoff)
            
        #find the unique kickoff times
        first_indices = season_df.loc[opp_match_selected].drop_duplicates(subset='kickoff_time', keep='first').index
        
        full_ooop = np.full(len(opponent_point_names), np.nan)
        
        opponents_of_opponents_points = season_df.loc[first_indices[-temporal_window:], "own_team_points"]
        
        if len(opponents_of_opponents_points):
            full_ooop[-len(opponents_of_opponents_points):] = opponents_of_opponents_points
        
        relevant_players =  opp_selected & (season_df['kickoff_time'] == kickoff)
        temp_train.loc[relevant_players, opponent_point_names] = full_ooop[::-1]
        
        
        for element_type in range(1,5):       
            #find all matches of the opponent before the current match
            opp_elem_selected =  opp_selected & (season_df['kickoff_time'] <= kickoff) & (season_df['element_type'] == element_type)
                
            #find the unique kickoff times
            first_indices = season_df.loc[opp_elem_selected].drop_duplicates(subset='kickoff_time', keep='first').index
            
            #initate
            full_oooep = [np.nan] * len(opponent_element_names)
            
            #get the own points of the opponent for the last X matches
            opponents_of_opponents_elements = season_df.loc[first_indices[-temporal_window:], "own_element_points"]
            
            if len(opponents_of_opponents_points):
                full_oooep[-len(opponents_of_opponents_elements):] = opponents_of_opponents_elements
            
            relevant_elements =  opp_selected & (season_df['kickoff_time'] == kickoff) & (season_df['element_type'] == element_type)
            temp_train.loc[relevant_elements, opponent_element_names] = full_oooep[::-1]
            
            # if np.isnan(full_oooep[0]) and kickoff > np.datetime64('2025-08-20T11:30:00.000000000'):
            #     a = djjdjdjdjjd

#set dtype
for col in opponent_point_names:
    temp_train[col] = temp_train[col].astype('Int64')
    
for col in opponent_element_names:
    temp_train[col] = temp_train[col].astype('float')
    
            
train_data = pd.concat([train, temp_train], axis=1)            


#we need everything in the saved file!!!
# selected = train_data["minutes"] >= 60
# train_data = train_data.loc[selected]
# train_data = train_data.drop(['minutes'], axis=1)


 
train_data.to_pickle(r'\\platon.uio.no\med-imb-u1\jorgels\\fantasy\\model_data.pkl')  # Set index=False to not include row indices
