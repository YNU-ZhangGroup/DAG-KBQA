import argparse
import os
import re
import itertools
import shutil
import numpy as np
from tqdm import tqdm
import time
import sys
import traceback

try:
    from generation.cwq_evaluate import cwq_evaluate_valid_results
    from generation.webqsp_evaluate_offcial import webqsp_evaluate_valid_results
    from components.utils import dump_json, load_json
    from executor.sparql_executor import execute_query_with_odbc, get_2hop_relations_with_odbc_wo_filter
    from executor.logic_form_util_cwq import lisp_to_sparql
    from entity_retrieval import surface_index_memory
except ImportError:
    print("Warning: modules not found. Ensure you are in the project root.")

from simcse import SimCSE

BEAM_SIZE = 10
CANDIDATE_K = 10 # Number of candidate relations
simcse_model = None

# Detects numeric literals before entity and type denormalization.
def is_number(t):
    t = str(t).replace(" , ",".").replace(", ",".").replace(" ,",".")
    try:
        float(t)
        return True
    except ValueError:
        pass
    try:
        import unicodedata
        unicodedata.numeric(t)
        return True
    except (TypeError, ValueError):
        pass
    return False

# Adds XML Schema dateTime typing to year and date tokens.
def type_checker(token:str):
    pattern_year = r"^\d{4}$"
    pattern_year_month = r"^\d{4}-\d{2}$"
    pattern_year_month_date = r"^\d{4}-\d{2}-\d{2}$"
    if re.match(pattern_year, token):
        if int(token) < 3000:
            token = token+"^^http://www.w3.org/2001/XMLSchema#dateTime"
    elif re.match(pattern_year_month, token):
        token = token+"^^http://www.w3.org/2001/XMLSchema#dateTime"
    elif re.match(pattern_year_month_date, token):
        token = token+"^^http://www.w3.org/2001/XMLSchema#dateTime"
    return token

# Normalizes Freebase date answers for exact-match comparison.
def date_post_process(date_string):
    pattern_year_month_date = r"^\d{4}-\d{2}-\d{2}$"
    pattern_year_month_date_moment = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"
    if re.match(pattern_year_month_date_moment, date_string):
        if date_string.endswith('05:12:00'):
            date_string = date_string.replace('05:12:00', '').strip()
    elif re.match(pattern_year_month_date, date_string):
        if date_string.endswith('-01-01'):
            date_string = date_string.replace('-01-01', '').strip()
    return date_string

# Parses prediction, dataset, split, and beam evaluation options.
def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='test', help='split to operate on')
    parser.add_argument('--pred_file', default='output_predictions.json', help='topk prediction file')
    parser.add_argument('--server_ip', default=None)
    parser.add_argument('--server_port', default=None)
    parser.add_argument('--qid',default=None,type=str)
    parser.add_argument('--test_batch_size', default=2)
    parser.add_argument('--dataset', default='WebQSP', type=str)
    parser.add_argument('--beam_size', default=50, type=int)
    parser.add_argument('--golden_ent', default=False, action='store_true')
    args = parser.parse_args()
    return args

# Restores entities and types.
def denormalize_s_expr_original(normed_expr, entity_label_map, type_label_map, surface_index):
    expr = normed_expr
    convert_map = {
        '( greater equal': '( ge', '( greater than':'( gt',
        '( less equal':'( le', '( less than':'( lt'
    }
    for k in convert_map:
        expr = expr.replace(k,convert_map[k])
        expr = expr.replace(k.upper(),convert_map[k])

    tokens = expr.split(' ')
    segments = []
    prev_left_bracket = False
    prev_left_par = False
    cur_seg = ''

    for t in tokens:
        if t=='[':
            prev_left_bracket=True
            if cur_seg: segments.append(cur_seg)
        elif t==']':
            prev_left_bracket=False
            cur_seg = cur_seg.strip()
            processed = False

            if not processed:
                if cur_seg.lower() in type_label_map:
                    cur_seg = type_label_map[cur_seg.lower()]
                    processed = True
                else:
                    if ' , ' in cur_seg:
                        if is_number(cur_seg):
                            cur_seg = cur_seg.replace(" , ",".").replace(" ,",".").replace(", ",".")
                        else:
                            cur_seg = cur_seg.replace(' , ',',').replace(',','.').replace(' ', '_')
                        processed = True
                    else:
                        search = True
                        if is_number(cur_seg):
                            search = False
                            cur_seg = cur_seg.replace(" , ",".").replace(" ,",".").replace(", ",".").replace(",","")
                        elif len(entity_label_map.keys()) != 0:
                            search = False
                            if cur_seg.lower() in entity_label_map:
                                cur_seg = entity_label_map[cur_seg.lower()]
                            else:
                                if simcse_model:
                                    try:
                                        similarities = simcse_model.similarity([cur_seg.lower()], list(entity_label_map.keys()))
                                        merged_list = list(zip([v for _,v in entity_label_map.items()], similarities[0]))
                                        sorted_list = sorted(merged_list, key=lambda x: x[1], reverse=True)[0]
                                        if sorted_list[1] > 0.2:
                                            cur_seg = sorted_list[0]
                                        else:
                                            search = True
                                    except:
                                        print(f"[Stage 1 Denorm SimCSE Error]")
                                        search = True
                                else:
                                    search = True

                        if search:
                            try:
                                facc1_cand_entities = surface_index.get_indexrange_entity_el_pro_one_mention(cur_seg,top_k=50)
                                if facc1_cand_entities:
                                    temp = []
                                    for key in list(facc1_cand_entities.keys())[1:]:
                                        if facc1_cand_entities[key] >= 0.001:
                                            temp.append(key)
                                    if len(temp) > 0:
                                        cur_seg = [list(facc1_cand_entities.keys())[0]]+temp
                                    else:
                                        cur_seg = list(facc1_cand_entities.keys())[0]
                            except:
                                print(f"[Stage 1 Denorm FACC1 Error]")
                                pass

            segments.append(cur_seg)
            cur_seg = ''
        else:
            if prev_left_bracket:
                cur_seg = cur_seg + ' '+t
            else:
                if t=='(':
                    prev_left_par = True
                    segments.append(t)
                else:
                    if prev_left_par:
                        if t in ['ge', 'gt', 'le', 'lt']: segments.append(t)
                        else: segments.append(t.upper())
                        prev_left_par = False
                    else:
                        if t != ')':
                            if t.lower() in entity_label_map:
                                t = entity_label_map[t.lower()]
                            else:
                                t = type_checker(t)
                        segments.append(t)

    combinations = [list(comb) for comb in itertools.islice(itertools.product(*[item if isinstance(item, list) else [item] for item in segments]), 1000)]
    exprs = [" ".join(s) for s in combinations]
    return exprs

# Executes top-k generated LFs with the original global retrieval strategy.
def execute_stage_1_original(normed_expr, entity_label_map, type_label_map, surface_index):
    try:
        denorm_sexprs = denormalize_s_expr_original(normed_expr, entity_label_map, type_label_map, surface_index)
    except:
        print(f"[Stage 1 Denorm Error] , exception occurred.")
        return 'null', []

    query_exprs = [d.replace('( ','(').replace(' )', ')') for d in denorm_sexprs]

    final_query = query_exprs[0]
    final_denotation = []

    for query_expr in query_exprs[:50]:
        try:
            if 'OR' in query_expr or 'WITH' in query_expr or 'PLUS' in query_expr:
                denotation = []
            else:
                sparql_query = lisp_to_sparql(query_expr)
                denotation = execute_query_with_odbc(sparql_query)
                denotation = [res.replace("http://rdf.freebase.com/ns/",'') for res in denotation]

                if len(denotation) == 0:
                    ents = set()
                    for item in sparql_query.replace('(', ' ( ').replace(')', ' ) ').split(' '):
                        if item.startswith("ns:m."): ents.add(item)

                    if ents:
                        addline = []
                        for i, ent in enumerate(list(ents)):
                            addline.append(f'{ent} rdfs:label ?en{i} . ')
                            addline.append(f'?ei{i} rdfs:label ?en{i} . ')
                            addline.append(f'FILTER (langMatches( lang(?en{i}), "EN" ) )')
                            sparql_query = sparql_query.replace(ent, f'?ei{i}')

                        clauses = sparql_query.split('\n')
                        for i, line in enumerate(clauses):
                            if "FILTER" in line and "isLiteral" in line:
                                clauses = clauses[:i+1] + addline + clauses[i+1:]
                                break
                        sparql_query = '\n'.join(clauses)
                        denotation = execute_query_with_odbc(sparql_query)
                        denotation = [res.replace("http://rdf.freebase.com/ns/",'') for res in denotation]

        except:

            print(f"[Stage 1 Exec Error (Ignored)] LF: {query_expr} | location: execute_stage_1_original() ")
            denotation = []

        if len(denotation) != 0:
            final_query = query_expr
            final_denotation = denotation
            break

    return final_query, final_denotation

# Denormalizes LF tokens while preserving relation slots for DAG repair.
def denormalize_s_expr_for_dag(normed_expr, entity_label_map, type_label_map, surface_index=None):
    print("Current LF under correction: " + normed_expr)
    expr = normed_expr
    convert_map = {
        'greater equal': 'GREATER_EQUAL',
        'greater than': 'GREATER_THAN',
        'less equal': 'LESS_EQUAL',
        'less than': 'LESS_THAN'
    }
    for k in convert_map:
        expr = expr.replace(k,convert_map[k]).replace(k.upper(),convert_map[k])

    tokens = expr.replace('(', ' ( ').replace(')', ' ) ').replace('[', ' [ ').replace(']', ' ] ').split()

    segments = []
    cur_seg = []
    in_bracket = False

    op_stack = []

    ALLOWED_OPS = [
        'JOIN', 'R', 'AND', 'OR', 'ARGMAX', 'ARGMIN', 'COUNT', 'TC',
        'GREATER_THAN', 'LESS_THAN', 'GREATER_EQUAL', 'LESS_EQUAL'
    ]

    COMPARATOR_CONTEXT = ['GREATER_THAN', 'LESS_THAN', 'GREATER_EQUAL', 'LESS_EQUAL']
    for t in tokens:
        if t == '(':
            segments.append(t)

            op_stack.append({'op': None, 'count': 0})

        elif t == ')':
            segments.append(t)
            if op_stack:
                op_stack.pop()

            if op_stack:
                op_stack[-1]['count'] += 1

        elif t == '[':
            in_bracket = True
            segments.append(t)

        elif t == ']':
            in_bracket = False
            raw_text = " ".join(cur_seg)
            cur_seg = []

            matched_id = raw_text

            is_relation_text = False

            if op_stack:
                parent = op_stack[-1]
                p_op = parent['op']
                p_count = parent['count']

                if p_op == 'R':
                    is_relation_text = True
                elif p_op == 'JOIN':

                    if p_count == 0:
                        is_relation_text = True

                    elif p_count == 1:
                        if len(op_stack) >= 2:
                            grandparent = op_stack[-2]

                            if grandparent['op'] in COMPARATOR_CONTEXT:
                                is_relation_text = True

                elif p_op in ['ARGMAX', 'ARGMIN', 'TC'] + COMPARATOR_CONTEXT and p_count == 1:
                    is_relation_text = True

            if is_relation_text:
                matched_id = raw_text
            else:

                if raw_text.lower() in entity_label_map:
                    matched_id = entity_label_map[raw_text.lower()]

                elif type_label_map and raw_text.lower() in type_label_map:
                    matched_id = type_label_map[raw_text.lower()]

                elif len(entity_label_map) > 0:
                    candidates = list(entity_label_map.keys())
                    try:
                        if not raw_text.startswith('m.') and not raw_text.startswith('g.'):
                            sims = simcse_model.similarity([raw_text.lower()], candidates)[0]
                            best_idx = np.argmax(sims)
                            if sims[best_idx] > 0.3:
                                matched_id = entity_label_map[candidates[best_idx]]
                    except:
                        print(f"[Stage 2 Denorm SimCSE Error]")

            if matched_id == raw_text:
                segments.append(raw_text)
            else:
                segments.append(matched_id)
            segments.append(']')

            if op_stack:
                op_stack[-1]['count'] += 1

        elif in_bracket:
            cur_seg.append(t)

        else:

            upper_t = t.upper()
            if upper_t in ALLOWED_OPS:
                segments.append(upper_t)

                if op_stack:
                    op_stack[-1]['op'] = upper_t
            else:

                val = t
                if t.lower() in entity_label_map:
                    val = entity_label_map[t.lower()]
                else:
                    val = type_checker(t)
                segments.append(val)

                if op_stack:
                    op_stack[-1]['count'] += 1

    return " ".join(segments).replace('[ ]', '')

# Represents an operator, relation, entity, or literal in the LF DAG.
class DAGNode:
    # Initializes a DAG node with payload fields and child nodes.
    def __init__(self, operator=None, relation=None, value=None):
        self.operator = operator
        self.relation = relation
        self.value = value
        self.children = []
        self.is_out = True
        self.execution_result = set()
    # Formats a DAG node for readable correction traces.
    def __repr__(self):
        if self.value: return f"Leaf(Val='{self.value}')"
        if self.relation and not self.operator: return f"Leaf(Rel='{self.relation}')"
        return f"Node({self.operator}, ch={len(self.children)})"
# Stores entities, scores, relation edits, and deferred constraints.
class CandidateResult:
    # Initializes one candidate state produced during DAG traversal.
    def __init__(self, entities, score=0.0, updates=None, defer_check=None):
        self.entities = entities
        self.score = score
        self.updates = updates if updates else []

        self.defer_check = defer_check
    # Formats candidate entity counts and scores for debugging.
    def __repr__(self):
        return f"Cand(n={len(self.entities)}, s={self.score:.4f}, defer={bool(self.defer_check)})"

# Implements DAG-KBQA topological retrieval and relation correction.
class DAGCorrector:
    # Stores the SimCSE scorer and optional entity surface index.
    def __init__(self, simcse_model, surface_index=None):
        self.model = simcse_model
        self.surface_index = surface_index

    # Parses a generated S-expression into a navigable DAG.
    def parse_sexpr(self, sexpr):
        sexpr = sexpr.replace('(', ' ( ').replace(')', ' ) ')
        tokens = sexpr.split()

        def _parse(token_iter):
            try: token = next(token_iter)
            except StopIteration: return None

            if token == '[':
                literal_tokens = []
                while True:
                    try: t = next(token_iter)
                    except StopIteration: break
                    if t == ']': break
                    literal_tokens.append(t)
                return DAGNode(value=" ".join(literal_tokens))

            if token == '(':
                try: op = next(token_iter)
                except StopIteration: return None

                if op == 'R':
                    rel_parts = []
                    while True:
                        try: next_t = next(token_iter)
                        except StopIteration: break
                        if next_t == ')': break
                        if next_t not in ['[', ']']: rel_parts.append(next_t)
                    return DAGNode(operator='R', relation=" ".join(rel_parts))

                node = DAGNode(operator=op)
                while True:
                    child = _parse(token_iter)

                    if child == ')' or child is None:
                        break

                    if child:
                        node.children.append(child)
                return node

            elif token == ')': return ')'
            else:
                val = token.replace('[', '').replace(']', '')
                if not val: return None
                return DAGNode(value=val)

        root = _parse(iter(tokens))
        return root

    # Separates relation slots from entity slots before local retrieval.
    def normalize_relations(self, node, is_strict_chain=False):
        if not node: return

        def to_schema_format(text):
            if not text: return ""
            raw = text.replace('"', '')
            return raw.replace(' , ', '.').replace(',', '.').replace(' ', '_')

        COMPARATORS = ['GREATER_THAN', 'LESS_THAN', 'GREATER_EQUAL', 'LESS_EQUAL']

        if node.operator == 'JOIN':
            for i, child in enumerate(node.children):
                if child.operator is None:
                    is_rel = False
                    if i == 0:
                        is_rel = True
                    else:
                        if is_strict_chain:
                            if not is_number(child.value): is_rel = True
                        else:
                            raw_val = str(child.value) if child.value else str(child.relation)
                            if raw_val:
                                raw_val = raw_val.replace('"', '')
                                if is_number(child.value): is_rel = False
                                elif raw_val.startswith(('m.', 'g.')): is_rel = False
                                else:

                                    has_space = ' ' in raw_val
                                    has_comma = ',' in raw_val
                                    if has_space:
                                        if has_comma:
                                            candidate = raw_val.replace(' , ', '.').replace(',', '.').replace(' ', '_')
                                            if '.' in candidate and candidate[0].islower(): is_rel = True
                                    else:
                                        if '.' in raw_val and raw_val[0].islower(): is_rel = True

                    if is_rel:
                        if child.value:
                            child.relation = to_schema_format(child.value)
                            child.value = None
                        elif child.relation:
                            child.relation = to_schema_format(child.relation)

        elif node.operator in COMPARATORS + ['ARGMAX', 'ARGMIN', 'TC']:

            if len(node.children) > 1:
                c1 = node.children[1]
                if c1.operator is None:
                    raw_val = str(c1.value) if c1.value else ""
                    if raw_val:
                        raw_val = raw_val.replace('"', '')

                        is_rel = False
                        has_space = ' ' in raw_val
                        has_comma = ',' in raw_val

                        if has_space:
                            if has_comma:
                                candidate = raw_val.replace(' , ', '.').replace(',', '.').replace(' ', '_')
                                if '.' in candidate and candidate[0].islower(): is_rel = True
                        else:
                            if '.' in raw_val and raw_val[0].islower(): is_rel = True

                        if is_rel:
                             c1.relation = to_schema_format(c1.value)
                             c1.value = None

        elif node.operator == 'R':
            if node.relation: node.relation = to_schema_format(node.relation)
            for child in node.children:
                if child.value:
                    child.relation = to_schema_format(child.value)
                    child.value = None

        for i, child in enumerate(node.children):
            next_strict = False
            if node.operator in COMPARATORS:
                if i == 0: next_strict = True
            elif node.operator == 'JOIN':
                next_strict = is_strict_chain
            self.normalize_relations(child, is_strict_chain=next_strict)

    # Serializes the corrected DAG back to an S-expression.
    def reconstruct_sexpr(self, node):

        def format_val_or_rel(val, is_relation_slot):
            if not val: return ""
            if val.upper() == 'NOW': return 'NOW'

            raw_val = val

            if raw_val.startswith('"') and raw_val.endswith('"'):
                raw_val = raw_val[1:-1]

            is_resource = False

            if is_relation_slot:
                is_resource = True

            elif '.' in raw_val and ' ' not in raw_val and raw_val[0].islower():
                is_resource = True

            elif raw_val.startswith(('m.', 'g.')) and ' ' not in raw_val:
                is_resource = True

            elif raw_val.startswith('?'):
                is_resource = True

            elif is_number(raw_val):

                clean_num = raw_val.replace(" , ", ".").replace(", ", ".").replace(" ,", ".")

                return f'"{clean_num}"'

            elif '^^' in raw_val:
                return val

            if is_resource:
                return raw_val
            else:

                safe_val = raw_val.replace(' ', '_')
                return f'"{safe_val}"'

        if node.value:
            return format_val_or_rel(node.value, is_relation_slot=False)

        if node.relation and not node.operator:
            return format_val_or_rel(node.relation, is_relation_slot=True)

        op_str = node.operator
        op_map = {
            'GREATER_THAN': 'gt', 'LESS_THAN': 'lt',
            'GREATER_EQUAL': 'ge', 'LESS_EQUAL': 'le'
        }
        if op_str in op_map: op_str = op_map[op_str]

        parts = [op_str]

        if node.operator == 'R':
            rel_body = node.relation if node.relation else (node.children[0].relation if node.children else "")
            return f"(R {rel_body})"

        if node.operator == 'JOIN' and node.relation:
             first_child_is_rel = False
             if node.children:
                 c0 = node.children[0]
                 if getattr(c0, 'relation', '') == node.relation: first_child_is_rel = True

             if not first_child_is_rel:
                 if node.is_out: parts.append(f"(R {node.relation})")
                 else: parts.append(node.relation)

        for child in node.children:
            parts.append(self.reconstruct_sexpr(child))

        return f"({' '.join(parts)})"

    # Collects grounded entity IDs appearing in DAG.
    def collect_entities_from_tree(self, node):
        entities = set()
        if node.value and (node.value.startswith('m.') or node.value.startswith('g.')):
            entities.add(node.value)
        for child in node.children:
            entities.update(self.collect_entities_from_tree(child))
        return entities

    # Links entity mentions to Freebase anchors through the surface index.
    def resolve_mention_to_anchors(self, mention_list):
        resolved_list = []
        seen = set()

        for mention in mention_list:
            if str(mention).startswith(('m.', 'g.')) or is_number(mention):
                if mention not in seen:
                    resolved_list.append(mention)
                    seen.add(mention)
                continue

            clean_text = mention.replace('"', '\\"')
            lit_val = f'"{clean_text}"@en'
            if lit_val not in seen:
                resolved_list.append(lit_val)
                seen.add(lit_val)

            if self.surface_index:
                try:
                    facc1_cand_entities = self.surface_index.get_indexrange_entity_el_pro_one_mention(mention, top_k=50)
                    if facc1_cand_entities:
                        cands = []
                        keys_list = list(facc1_cand_entities.keys())
                        if len(keys_list) > 0:
                            cands.append(keys_list[0])
                        for key in keys_list[1:]:
                            if facc1_cand_entities[key] >= 0.001:
                                cands.append(key)

                        for mid in cands:
                            if mid not in seen:
                                resolved_list.append(mid)
                                seen.add(mid)

                        if cands:
                            print(f"      [Entity Linking] FACC1 found {len(cands)} candidates for '{mention}' (Top: {cands[:3]})")
                except:
                    print(f"[Resolve Mention Error]")

        return resolved_list

    # Retrieves local one-hop relation candidates around anchor entities.
    def get_1hop_candidates(self, anchor_ids, is_out):
        candidates = set()
        if not anchor_ids: return list(candidates)
        expanded_anchors = self.resolve_mention_to_anchors(list(anchor_ids))
        valid_mids = [m for m in expanded_anchors if str(m).startswith('m.') or str(m).startswith('g.')]
        literals = [l for l in expanded_anchors if l not in valid_mids and not is_number(l)]

        if valid_mids:
            uris = [f"<http://rdf.freebase.com/ns/{mid.replace('ns:', '')}>" for mid in valid_mids[:20]]
            batch_uris = " ".join(uris)
            common_filter = 'FILTER (!regex(?p, "wikipedia", "i") && !regex(?p, "common", "i") && regex(?p, "http://rdf.freebase.com/ns/"))'
            if is_out:
                query = f"SELECT DISTINCT ?p WHERE {{ VALUES ?s {{ {batch_uris} }} ?s ?p ?o . {common_filter} }} LIMIT 1000"
            else:
                query = f"SELECT DISTINCT ?p WHERE {{ VALUES ?o {{ {batch_uris} }} ?s ?p ?o . {common_filter} }} LIMIT 1000"
            try:
                results = execute_query_with_odbc(query)
                for r in results:
                    val = r[0] if isinstance(r, (list, tuple)) else r
                    candidates.add(str(val).replace("http://rdf.freebase.com/ns/", ""))
            except: print(f"Exception, location: get_1hop_candidates() ")
        if literals and not is_out:
            lit_vals = " ".join(literals[:10])
            common_filter = 'FILTER (!regex(?p, "wikipedia", "i") && !regex(?p, "common", "i") && regex(?p, "http://rdf.freebase.com/ns/"))'
            query = f"SELECT DISTINCT ?p WHERE {{ VALUES ?o {{ {lit_vals} }} ?s ?p ?o . {common_filter} }} LIMIT 1000"
            try:
                results = execute_query_with_odbc(query)
                for r in results:
                    val = r[0] if isinstance(r, (list, tuple)) else r
                    candidates.add(str(val).replace("http://rdf.freebase.com/ns/", ""))
            except: print(f"Exception, location: get_1hop_candidates()")
        return list(candidates)

    # Executes one relation hop in the selected incoming or outgoing direction.
    def execute_hop(self, anchor_ids, relation, is_out):
        next_nodes = set()
        if not anchor_ids or not relation: return next_nodes
        expanded_anchors = self.resolve_mention_to_anchors(list(anchor_ids))
        valid_mids = [m for m in expanded_anchors if str(m).startswith('m.') or str(m).startswith('g.')]
        literals = [l for l in expanded_anchors if l not in valid_mids and not is_number(l)]
        rel_uri = f"<http://rdf.freebase.com/ns/{relation}>"

        if valid_mids:
            batch_size = 50
            processing_mids = valid_mids[:100]
            for i in range(0, len(processing_mids), batch_size):
                batch = processing_mids[i:i+batch_size]
                uris = [f"<http://rdf.freebase.com/ns/{mid.replace('ns:', '')}>" for mid in batch]
                batch_uris = " ".join(uris)
                if is_out:
                    query = f"SELECT DISTINCT ?o WHERE {{ VALUES ?s {{ {batch_uris} }} ?s {rel_uri} ?o . }} LIMIT 2000"
                else:
                    query = f"SELECT DISTINCT ?s WHERE {{ VALUES ?o {{ {batch_uris} }} ?s {rel_uri} ?o . }} LIMIT 2000"
                try:
                    results = execute_query_with_odbc(query)
                    for r in results:
                        val = r[0] if isinstance(r, (list, tuple)) else r
                        if "http://rdf.freebase.com/ns/" in str(val): next_nodes.add(str(val).split("/")[-1])
                        elif "^^" in str(val) or is_number(str(val)): next_nodes.add(str(val))
                except: print(f"Exception, location: execute_hop() ")
        if literals and not is_out:
            lit_batch = " ".join(literals[:20])
            query = f"SELECT DISTINCT ?s WHERE {{ VALUES ?o {{ {lit_batch} }} ?s {rel_uri} ?o . }} LIMIT 2000"
            try:
                results = execute_query_with_odbc(query)
                for r in results:
                    val = r[0] if isinstance(r, (list, tuple)) else r
                    if "http://rdf.freebase.com/ns/" in str(val): next_nodes.add(str(val).split("/")[-1])
            except: print(f"Exception, location: execute_hop() ")
        return next_nodes

    # Propagates entity sets bottom-up while repairing DAG relation nodes.
    def bottom_up_correct(self, node, forbidden=set()):
        if node.value:
            if str(node.value).startswith(('m.', 'g.')) or is_number(node.value) or '^^' in str(node.value):
                return [CandidateResult(entities={node.value}, score=1.0)]

            if self.surface_index:
                try:
                    resolved_mids = self.resolve_mention_to_anchors([node.value])
                    valid_mids = [m for m in resolved_mids if str(m).startswith('m.')]
                    if valid_mids:

                        return [CandidateResult(
                            entities={valid_mids[0]},
                            score=1.0,
                            updates=[(node, valid_mids[0])]
                        )]
                except: pass

            return [CandidateResult(entities={node.value}, score=1.0)]

        if node.relation and not node.children and not node.operator:
             return [CandidateResult(entities={node.relation}, score=1.0)]
        child_candidates_list = []
        for child in node.children:
            child_candidates_list.append(self.bottom_up_correct(child, forbidden))

        if node.operator in ['TC', 'GREATER_THAN', 'LESS_THAN', 'GREATER_EQUAL', 'LESS_EQUAL']:
            current_anchors = set()
            best_child_cand = None
            if child_candidates_list:
                cand_list = child_candidates_list[0]
                if cand_list:
                    best_in_child = sorted(cand_list, key=lambda x: x.score, reverse=True)[0]

                    best_child_cand = best_in_child
                    if best_in_child.entities:

                        for e in best_in_child.entities:
                            if str(e).startswith(('m.', 'g.')):
                                current_anchors.add(e)

            rel_str = "Unknown"
            year_val = "Unknown"
            rel_node = None

            if node.operator == 'TC':
                if len(node.children) > 1:
                    c1 = node.children[1]
                    if c1.relation: rel_str = c1.relation; rel_node = c1
                    elif c1.value: rel_str = c1.value; rel_node = c1
                if len(node.children) > 2:
                    c2 = node.children[2]
                    if c2.value: year_val = c2.value
            else:
                if len(node.children) > 0:
                    c0 = node.children[0]
                    if c0.relation: rel_str = c0.relation; rel_node = c0
                    elif c0.value and not is_number(c0.value) and not str(c0.value).startswith(('m.', 'g.')):
                        rel_str = c0.value; rel_node = c0
                if len(node.children) > 1:
                    c1 = node.children[1]
                    if c1.value: year_val = c1.value

            if rel_str and rel_str != "Unknown":
                rel_str = rel_str.replace(' , ', '.').replace(', ', '.').replace(' ', '_')

            print(f"\n[DAG DEBUG] {node.operator} Node Processing. Anchors: {len(current_anchors)}")
            print(f"      Relation: {rel_str}, Year: {year_val}")

            if not current_anchors:
                updates = best_child_cand.updates if best_child_cand else []
                defer_info = {
                    'rel': rel_str,
                    'op': node.operator,
                    'val': year_val,
                    'rel_node': rel_node
                }

                print(f"      [Defer] Anchors missing. Deferring check: {rel_str}")
                return [CandidateResult(set(), 1.0, updates=updates, defer_check=defer_info)]

            candidates = self.get_1hop_candidates(current_anchors, is_out=True)
            print(f"      Candidates Found: {len(candidates)}")

            valid_candidates = []
            if candidates:
                query_text = rel_str.replace('.', ' ').replace('_', ' ')
                cand_texts = [c.replace('.', ' ').replace('_', ' ') for c in candidates]
                try:
                    query_vec = self.model.encode([query_text])
                    cand_vecs = self.model.encode(cand_texts)
                    scores = np.inner(query_vec, cand_vecs)[0]
                    if rel_str in candidates: scores[candidates.index(rel_str)] = 2.0
                    top_indices = np.argsort(scores)[-CANDIDATE_K:][::-1]
                    clean_year = year_val.split('^^')[0] if '^^' in year_val else year_val

                    print(f"      [Candidates Top-{CANDIDATE_K}]:")
                    for idx in top_indices:
                        cand_rel = candidates[idx]
                        score_val = scores[idx]
                        label = "[Exact]" if score_val > 1.0 else f"{score_val:.4f}"

                        valid_filtered = set()
                        valid_mids = [mid for mid in current_anchors if str(mid).startswith('m.')]
                        batch_size = 20
                        for i in range(0, min(len(valid_mids), batch_size), batch_size):
                            batch = valid_mids[i:i+batch_size]
                            uris = [f"<http://rdf.freebase.com/ns/{mid.replace('ns:', '')}>" for mid in batch]
                            batch_uris = " ".join(uris)
                            if node.operator == 'TC':
                                sparql_filter = f'FILTER(regex(str(?o), "{clean_year}"))'
                            else:
                                op_map = {'GREATER_THAN': '>', 'LESS_THAN': '<', 'GREATER_EQUAL': '>=', 'LESS_EQUAL': '<='}
                                op_sym = op_map.get(node.operator, '>')
                                sparql_filter = f'FILTER(str(?o) {op_sym} "{clean_year}")'

                            sparql = f"""SELECT DISTINCT ?s WHERE {{ VALUES ?s {{ {batch_uris} }} ?s <http://rdf.freebase.com/ns/{cand_rel}> ?o . {sparql_filter} }} LIMIT 500"""
                            try:
                                res = execute_query_with_odbc(sparql)
                                for r in res:
                                    val = r[0] if isinstance(r, (list, tuple)) else r
                                    if "http://rdf.freebase.com/ns/" in str(val): valid_filtered.add(str(val).split("/")[-1])
                            except: pass

                        if valid_filtered:
                            new_updates = []
                            if best_child_cand: new_updates.extend(best_child_cand.updates)
                            if rel_node: new_updates.append((rel_node, cand_rel))
                            valid_candidates.append(CandidateResult(valid_filtered, float(score_val), new_updates))
                            print(f"         {label} : {cand_rel}——[Hit] Selected，(Found {len(valid_filtered)}+ results)")
                            if len(valid_candidates) >= BEAM_SIZE: break
                        else:
                             print(f"         {label} : {cand_rel}——[Skip] (No entities matched year '{clean_year}')")
                except: print(f"[ {node.operator} Error!! ]")

            if not valid_candidates:
                print(f"      [Fail] No valid {node.operator} candidates found.")
                updates = best_child_cand.updates if best_child_cand else []
                return [CandidateResult(set(), 0.0, updates=updates)]
            return valid_candidates

        elif node.operator == 'JOIN':
            target_rel = None
            target_node = None
            is_out = True
            rel_child_idx = -1

            for i, child in enumerate(node.children):

                if child.operator == 'R':
                    rel_child_idx = i
                    target_node = child
                    is_out = True

                    if child.relation: target_rel = child.relation

                    elif child.children and child.children[0].relation: target_rel = child.children[0].relation
                    elif child.children and child.children[0].value: target_rel = child.children[0].value
                    break

                elif child.relation:
                    if i == 0:
                        rel_child_idx = i
                        target_node = child
                        target_rel = child.relation
                        is_out = False
                        break

            if not target_rel and rel_child_idx != -1:
                if child_candidates_list and len(child_candidates_list) > rel_child_idx:
                    rel_candidates = child_candidates_list[rel_child_idx]

                    if rel_candidates:

                        best_rel_res = sorted(rel_candidates, key=lambda x: x.score, reverse=True)[0]
                        if best_rel_res.entities:

                            target_rel = next(iter(best_rel_res.entities))

            current_anchors = set()
            best_child_cand = None
            updates_from_anchors = []

            if child_candidates_list:
                for i, cand_list in enumerate(child_candidates_list):
                    if i == rel_child_idx: continue
                    if not cand_list: continue
                    best_in_child = sorted(cand_list, key=lambda x: x.score, reverse=True)[0]

                    updates_from_anchors.extend(best_in_child.updates)
                    best_child_cand = best_in_child

                    if best_in_child.entities:
                        for e in best_in_child.entities:
                            if str(e).startswith(('m.', 'g.')):
                                current_anchors.add(e)
                        if current_anchors: break

            if not target_rel:
                return [CandidateResult(current_anchors, 1.0, updates=updates_from_anchors)] if current_anchors else [CandidateResult(set(), 0.0, updates=updates_from_anchors)]
            if not current_anchors:
                return [CandidateResult(set(), 1.0, updates=updates_from_anchors)]

            candidates = self.get_1hop_candidates(current_anchors, is_out)
            print(f"\n[DAG DEBUG] Node: JOIN | Rel: '{target_rel}' | Dir: {'OUT' if is_out else 'IN'}")
            print(f"      Anchors: {list(current_anchors)[:3]}... (Total: {len(current_anchors)})")
            print(f"      Candidates Found: {len(candidates)}")

            valid_candidates = []
            if candidates:
                query_text = target_rel.replace('.', ' ').replace('_', ' ')
                cand_texts = [c.replace('.', ' ').replace('_', ' ') for c in candidates]
                try:
                    query_vec = self.model.encode([query_text])
                    cand_vecs = self.model.encode(cand_texts)
                    scores = np.inner(query_vec, cand_vecs)[0]

                    if target_rel in candidates: scores[candidates.index(target_rel)] = 2.0
                    top_indices = np.argsort(scores)[-CANDIDATE_K:][::-1]

                    print(f"      [Candidates Top-{CANDIDATE_K}]:")
                    for idx in top_indices:
                        cand_rel = candidates[idx]
                        score_val = scores[idx]
                        label = "[Exact]" if score_val > 1.0 else f"{score_val:.4f}"

                        temp_res = self.execute_hop(current_anchors, cand_rel, is_out)
                        clean_res = set()
                        for r in temp_res:
                            check_val = r.split('/')[-1] if '/' in r else r
                            if check_val not in forbidden: clean_res.add(r)
                        res_str = f"{len(temp_res)} results"
                        if len(temp_res) != len(clean_res): res_str += f" ({len(clean_res)} valid)"

                        if clean_res:
                            new_updates = []
                            new_updates.extend(updates_from_anchors)

                            if target_node:
                                if target_node.operator == 'R' and target_node.children:
                                    new_updates.append((target_node.children[0], cand_rel))
                                else:
                                    new_updates.append((target_node, cand_rel))

                            valid_candidates.append(CandidateResult(clean_res, float(score_val), new_updates))
                            print(f"         {label} : {cand_rel}——[Hit] Selected，(Found {res_str})")
                            if len(valid_candidates) >= BEAM_SIZE: break
                        else:
                            print(f"         {label} : {cand_rel}——[Skip] (All filtered/empty)")
                except: print(f"[ SimCSE Error!! ]")

            if not valid_candidates:
                print(f"      [Fail] SimCSE failed. Trying original: '{target_rel}'")
                temp_res = self.execute_hop(current_anchors, target_rel, is_out)

                final_updates = []
                final_updates.extend(updates_from_anchors)
                if temp_res:
                     valid_candidates.append(CandidateResult(temp_res, 0.5, final_updates))
                else:
                    return [CandidateResult(set(), 0.0, updates=final_updates)]

            return valid_candidates if valid_candidates else [CandidateResult(set(), 0.0, updates=updates_from_anchors)]

        elif node.operator == 'AND':
            if not child_candidates_list: return [CandidateResult(set(), 0.0)]

            all_child_updates = []
            for cand_list in child_candidates_list:
                if cand_list:
                    best = sorted(cand_list, key=lambda x: x.score, reverse=True)[0]
                    all_child_updates.extend(best.updates)

            if len(child_candidates_list) < 2:
                return [CandidateResult(set(), 0.0, updates=all_child_updates)]

            left_opts = child_candidates_list[0]
            right_opts = child_candidates_list[1]

            defer_constraint = None
            provider_candidates = []
            base_updates = []

            best_left = sorted(left_opts, key=lambda x: x.score, reverse=True)[0] if left_opts else None
            best_right = sorted(right_opts, key=lambda x: x.score, reverse=True)[0] if right_opts else None

            if best_left and best_left.defer_check and best_right and best_right.entities:
                defer_constraint = best_left.defer_check
                provider_candidates = right_opts
                base_updates = best_left.updates
                print(f"[AND DEBUG] JIT Correction Triggered from LEFT: {defer_constraint['rel']}")
            elif best_right and best_right.defer_check and best_left and best_left.entities:
                defer_constraint = best_right.defer_check
                provider_candidates = left_opts
                base_updates = best_right.updates
                print(f"[AND DEBUG] JIT Correction Triggered from RIGHT: {defer_constraint['rel']}")

            if defer_constraint:
                verified_results = []
                raw_rel_str = defer_constraint['rel']
                check_op = defer_constraint['op']
                check_val = defer_constraint['val']
                clean_year = check_val.split('^^')[0] if '^^' in check_val else check_val
                rel_node_to_update = defer_constraint.get('rel_node')

                try:
                    q_text = raw_rel_str.replace('.', ' ').replace('_', ' ')
                    q_vec = self.model.encode([q_text])
                except: q_vec = None

                op_map = {'GREATER_THAN': '>', 'LESS_THAN': '<', 'GREATER_EQUAL': '>=', 'LESS_EQUAL': '<='}
                op_sym = op_map.get(check_op, '>')

                for cand in provider_candidates:
                    if not cand.entities: continue
                    valid_mids = [m for m in cand.entities if str(m).startswith('m.')]
                    if not valid_mids: continue

                    actual_rels = self.get_1hop_candidates(valid_mids, is_out=True)
                    if not actual_rels: continue

                    best_match_rel = raw_rel_str
                    if q_vec is not None and actual_rels:
                        try:
                            c_texts = [r.replace('.', ' ').replace('_', ' ') for r in actual_rels]
                            c_vecs = self.model.encode(c_texts)
                            sims = np.inner(q_vec, c_vecs)[0]
                            best_idx = np.argmax(sims)
                            if sims[best_idx] > 0.3:
                                best_match_rel = actual_rels[best_idx]
                        except: pass

                    passed_entities = set()
                    batch_size = 50
                    for i in range(0, min(len(valid_mids), batch_size), batch_size):
                        batch = valid_mids[i:i+batch_size]
                        uris = [f"<http://rdf.freebase.com/ns/{mid.replace('ns:', '')}>" for mid in batch]
                        batch_uris = " ".join(uris)

                        if check_op == 'TC':
                            sparql_filter = f'FILTER(regex(str(?o), "{clean_year}"))'
                        else:
                            sparql_filter = f'FILTER(str(?o) {op_sym} "{clean_year}")'

                        sparql = f"""SELECT DISTINCT ?s WHERE {{ VALUES ?s {{ {batch_uris} }} ?s <http://rdf.freebase.com/ns/{best_match_rel}> ?o . {sparql_filter} }} LIMIT 200"""
                        try:
                            res = execute_query_with_odbc(sparql)
                            for r in res:
                                val = r[0] if isinstance(r, (list, tuple)) else r
                                if "http://rdf.freebase.com/ns/" in str(val): passed_entities.add(str(val).split("/")[-1])
                        except: pass

                    if passed_entities:
                        final_updates = list(base_updates) + list(cand.updates)
                        if rel_node_to_update and best_match_rel != raw_rel_str:
                            final_updates.append((rel_node_to_update, best_match_rel))

                        new_score = cand.score + 100.0
                        verified_results.append(CandidateResult(passed_entities, new_score, final_updates))

                        print(f"   [AND Hit] Candidate passed. Corrected Rel: {best_match_rel}")

                if verified_results:
                    verified_results.sort(key=lambda x: x.score, reverse=True)
                    return verified_results
                else:
                    print(f"   [AND Fail] No candidates passed constraint.")

            intersections = []
            for l_cand in left_opts:
                for r_cand in right_opts:
                    intersection = l_cand.entities.intersection(r_cand.entities)
                    base_score = l_cand.score + r_cand.score
                    combined_score = base_score + 100.0 if intersection else base_score
                    combined_updates = l_cand.updates + r_cand.updates
                    intersections.append(CandidateResult(intersection, combined_score, combined_updates))

            intersections.sort(key=lambda x: x.score, reverse=True)

            if intersections and intersections[0].entities:
                top_res = intersections[0]
            else:
                top_res = CandidateResult(set(), 0.0, updates=all_child_updates)

            print(f"[DAG DEBUG] AND Result: {len(top_res.entities)}")
            return [top_res]

        elif node.operator in ['ARGMAX', 'ARGMIN']:
            source_candidates = []
            relation_str = None
            relation_node = None

            if len(node.children) >= 2:
                if child_candidates_list and len(child_candidates_list) > 0:
                    source_candidates = child_candidates_list[0]

                rel_child = node.children[1]
                if rel_child.relation:
                    relation_str = rel_child.relation; relation_node = rel_child
                elif rel_child.value:
                    relation_str = rel_child.value; relation_node = rel_child

            if not source_candidates or not relation_str:
                return [CandidateResult(set(), 0.0)]

            print(f"\n[DAG DEBUG] Node: {node.operator} | Rel: '{relation_str}'")
            print(f"      Source Candidates (Beam): {len(source_candidates)}")

            ref_anchors = set()
            for sc in source_candidates:
                if sc.entities:
                    ref_anchors = sc.entities; break

            rel_candidates_str = self.get_1hop_candidates(ref_anchors, is_out=True)

            valid_results = []

            if rel_candidates_str:
                query_text = relation_str.replace('.', ' ').replace('_', ' ')
                cand_texts = [c.replace('.', ' ').replace('_', ' ') for c in rel_candidates_str]
                try:
                    q_vec = self.model.encode([query_text])
                    c_vecs = self.model.encode(cand_texts)
                    scores = np.inner(q_vec, c_vecs)[0]
                    top_indices = np.argsort(scores)[-CANDIDATE_K:][::-1]

                    print(f"      [Rel Candidates Top-{CANDIDATE_K}]:")
                    for idx in top_indices:
                        r_cand = rel_candidates_str[idx]
                        r_score = scores[idx]
                        print(f"         {r_score:.4f} : {r_cand}")

                        for src_cand in source_candidates:
                            if not src_cand.entities: continue

                            valid_mids = [m for m in src_cand.entities if str(m).startswith('m.')]
                            if not valid_mids: continue

                            batch_uris = " ".join([f"<http://rdf.freebase.com/ns/{m}>" for m in valid_mids[:20]])
                            order = "DESC" if node.operator == 'ARGMAX' else "ASC"

                            sparql = f"""
                            SELECT DISTINCT ?s WHERE {{
                                VALUES ?s {{ {batch_uris} }}
                                ?s <http://rdf.freebase.com/ns/{r_cand}> ?o .
                            }} ORDER BY {order}(?o) LIMIT 1
                            """
                            try:
                                res_raw = execute_query_with_odbc(sparql)
                                extracted = set()
                                for r in res_raw:
                                    val = r[0] if isinstance(r, (list, tuple)) else r
                                    if "http://rdf.freebase.com/ns/" in str(val): extracted.add(str(val).split("/")[-1])

                                if extracted:
                                    new_updates = src_cand.updates + [(relation_node, r_cand)]
                                    final_score = src_cand.score + float(r_score)
                                    valid_results.append(CandidateResult(extracted, final_score, new_updates))
                                    print(f"      [Hit] Src(s={src_cand.score:.2f}) + Rel('{r_cand}') -> {list(extracted)}")
                            except: pass

                            if len(valid_results) >= BEAM_SIZE: break
                        if len(valid_results) >= BEAM_SIZE: break

                except: print(f"[ ArgMax Error!! ]")

            if not valid_results:
                return [CandidateResult(set(), 0.0)]

            return valid_results

        else:
            return child_candidates_list[0] if child_candidates_list else [CandidateResult(set(), 0.0)]

dag_corrector = None

# Runs DAG correction on a failed LF and executes the repaired form.
def execute_stage_2_dag(denormed_sexpr):
    try:
        global dag_corrector
        if dag_corrector is None:
             dag_corrector = DAGCorrector(simcse_model)

        root = dag_corrector.parse_sexpr(denormed_sexpr)
        if not root: return denormed_sexpr, [], 0.0

        dag_corrector.normalize_relations(root)

        forbidden_entities = dag_corrector.collect_entities_from_tree(root)
        print(f"[DEBUG] Forbidden Entities: {forbidden_entities}")

        final_candidates = dag_corrector.bottom_up_correct(root, forbidden=forbidden_entities)

        if not final_candidates:
            return denormed_sexpr, [], 0.0

        best_candidate = sorted(final_candidates, key=lambda x: x.score, reverse=True)[0]

        print(f"[DEBUG] Main received {len(best_candidate.updates)} updates.")
        for u_node, u_val in best_candidate.updates:
            print(f"  -> Update: {u_val}")

        for node_obj, new_rel in best_candidate.updates:

            if node_obj.relation is not None:
                node_obj.relation = new_rel

            elif node_obj.value is not None and not is_number(node_obj.value):
                node_obj.value = new_rel

            else:

                if str(new_rel).startswith('m.'):
                    node_obj.value = new_rel
                else:
                    node_obj.relation = new_rel

        corrected_sexpr = dag_corrector.reconstruct_sexpr(root)
        print(f"[Debug] Reconstructed: {corrected_sexpr}")

        sparql = lisp_to_sparql(corrected_sexpr)
        denotation = execute_query_with_odbc(sparql)
        raw_results = [res.replace("http://rdf.freebase.com/ns/",'') for res in denotation]

        final_results = []
        for res in raw_results:
            if res in forbidden_entities: continue
            if re.match(r'^[mg]\.', res):
                final_results.append(res)
            elif res.startswith('"'):
                if '@en' in res or '"^^' in res:
                    final_results.append(res)
            else:
                final_results.append(res)

        return corrected_sexpr, final_results, best_candidate.score
    except:
        print(f"[Execution Error] during execute_stage_2_dag()")
        traceback.print_exc()
        return denormed_sexpr, [], 0.0

# Evaluates beams.
def aggressive_top_k_eval_new(split, predict_file, dataset):
    if dataset == "CWQ":
        train_gen_dataset = load_json('data/CWQ/generation/merged/CWQ_train.json')
        test_gen_dataset = load_json(f'data/CWQ/generation/merged/CWQ_{split}.json')
    elif dataset == "WebQSP":
        train_gen_dataset = load_json('data/WebQSP/generation/merged/WebQSP_train.json')
        test_gen_dataset = load_json(f'data/WebQSP/generation/merged/WebQSP_{split}.json')

    gen_dataset = train_gen_dataset if split=='train' else test_gen_dataset
    predictions = load_json(predict_file)
    if len(predictions) != len(gen_dataset):
        raise ValueError("Prediction count does not match the selected dataset split.")
    for record in predictions:
        record['predictions'] = [
            item if isinstance(item, str) else item[0]
            for item in record['predictions']
        ]
    dirname = os.path.dirname(predict_file)
    filename = os.path.basename(predict_file)

    if dataset == "CWQ":
        train_type_map = load_json(f"data/CWQ/generation/label_maps/CWQ_train_type_label_map.json")
    elif dataset == "WebQSP":
        train_type_map = load_json(f"data/WebQSP/generation/label_maps/WebQSP_train_type_label_map.json")
    train_type_map = {l.lower():t for t,l in train_type_map.items()}

    print("Loading Entity Surface Index...")
    surface_index = surface_index_memory.EntitySurfaceIndexMemory(
        "data/common_data/facc1/entity_list_file_freebase_complete_all_mention",
        "data/common_data/facc1/surface_map_file_freebase_complete_all_mention",
        "data/common_data/facc1/freebase_complete_all_mention")

    global dag_corrector
    dag_corrector = DAGCorrector(simcse_model, surface_index)

    ex_cnt = 0
    top_hit = 0
    lines = []
    official_lines = []
    failed_preds = []

    gen_executable_cnt = 0
    final_executable_cnt = 0

    total_processed_lf_count = 0
    total_llm_candidate_count = 0

    for (pred, gen_feat) in tqdm(zip(predictions, gen_dataset), total=len(gen_dataset), desc=f'Evaluating {split}'):
        qid = gen_feat['ID']
        denormed_pred = []
        entity_label_map = {v.lower(): k for k, v in list(gen_feat['gold_entity_map'].items())} if args.golden_ent else {}

        executable_index = None
        lf = None
        answers = []

        current_beam_size = len(pred['predictions'])
        total_llm_candidate_count += current_beam_size

        stage1_attempts = 0

        for rank, p in enumerate(pred['predictions']):
            stage1_attempts += 1
            query, ans = execute_stage_1_original(p, entity_label_map, train_type_map, surface_index)

            if ans and len(ans) > 0:
                executable_index = rank
                lf = query
                answers = ans
                denormed_pred.append(query)
                break
            else:
                denormed_pred.append(query)

        if executable_index is None:

            print(f"\n[Info] QID {qid}: Round 1 failed for all candidates. Entering Stage 2 (DAG Correction)...")
            denormed_pred = []
            stage2_attempts = 0

            for rank, p in enumerate(pred['predictions']):
                stage2_attempts += 1
                try:
                    normed_expr_dag = denormalize_s_expr_for_dag(p, entity_label_map, train_type_map, surface_index)

                    query, ans, dag_score = execute_stage_2_dag(normed_expr_dag)
                    denormed_pred.append(query)

                    if ans and len(ans) > 0:

                        executable_index = rank
                        lf = query
                        answers = ans
                        print(f"[Hit] Early Stopping at rank {rank}. Score: {dag_score:.4f}")
                        break

                except:
                    print(f"[ Stage 2 Loop Error!! ]")
                    denormed_pred.append(p)

            total_processed_lf_count += stage2_attempts

            if executable_index is None:
                print(f"[Info] QID {qid}: Stage 2 also FAILED.")
        else:

            total_processed_lf_count += stage1_attempts

        answers = [date_post_process(ans) for ans in list(answers)]

        try:
             rank0_normed = denormalize_s_expr_original(pred['predictions'][0], entity_label_map, train_type_map, surface_index)[0]
             if rank0_normed.lower() == gen_feat['sexpr'].lower():
                 ex_cnt += 1
        except: pass

        if executable_index is not None:
            lines.append({
                'qid': qid,
                'execute_index': executable_index,
                'logical_form': lf,
                'answer': answers,
                'gt_sexpr': gen_feat['sexpr'],
                'pred': pred,
                'denormed_pred': denormed_pred
            })
            official_lines.append({"QuestionId": qid, "Answers": answers})

            if executable_index == 0: top_hit += 1
            gen_executable_cnt += 1
            final_executable_cnt += 1
        else:
            failed_preds.append({'qid': qid, 'gt_sexpr': gen_feat['sexpr'], 'pred': pred})

    print('STR Match', ex_cnt/ len(predictions))
    print('TOP 1 Executable', top_hit/ len(predictions))
    print('Gen Executable', gen_executable_cnt/ len(predictions))
    print('Final Executable', final_executable_cnt/ len(predictions))

    print("\n" + "="*50)
    print("EFFICIENCY STATISTICS REPORT (EARLY STOPPING MODE)")
    print("="*50)
    print(f"Total LLM Candidates Generated: {total_llm_candidate_count}")
    print(f"Total Processed LFs (Touched):  {total_processed_lf_count}")
    print(f"Average Processed per Question: {total_processed_lf_count/len(gen_dataset):.4f}")
    print("="*50 + "\n")

    result_file = os.path.join(dirname,f'{filename}_gen_sexpr_results.json')
    official_results_file = os.path.join(dirname,f'{filename}_gen_sexpr_results_official_format.json')
    dump_json(lines, result_file, indent=4)
    dump_json(official_lines, official_results_file, indent=4)
    dump_json(failed_preds,os.path.join(dirname,f'{filename}_gen_failed_results.json'),indent=4)

    if dataset == "CWQ":
        args.pred_file = result_file
        cwq_evaluate_valid_results(args)
    else:
        args.pred_file = official_results_file
        webqsp_evaluate_valid_results(args)

if __name__=='__main__':
    args = _parse_args()
    simcse_model = SimCSE(os.environ.get(
        "DAGKBQA_SIMCSE_MODEL", "princeton-nlp/unsup-simcse-roberta-large"
    ))
    if args.server_ip and args.server_port:
        import ptvsd
        print("Waiting for debugger attach...",flush=True)
        ptvsd.enable_attach(address=(args.server_ip, args.server_port))
        ptvsd.wait_for_attach()
    if args.golden_ent:
        new_dir_path = os.path.join(os.path.dirname(args.pred_file),'golden_ent_predict')
        if not os.path.exists(new_dir_path): os.makedirs(new_dir_path)
        new_dir_name = os.path.join(new_dir_path,args.pred_file.split('/')[-1])
        shutil.copyfile(args.pred_file, new_dir_name)
        args.pred_file = new_dir_name
    aggressive_top_k_eval_new(args.split, args.pred_file, args.dataset)
