import re
import os
from tqdm import tqdm
from components.utils import *
from components.expr_parser import parse_s_expr
from executor.sparql_executor import execute_query, execute_query_with_odbc
from executor.logic_form_util import lisp_to_sparql

# Signals WebQSP SPARQL patterns that need manual handling.
class ParseError(Exception):
    pass

# Parses WebQSP SPARQL queries into intermediate S-expressions.
class Parser:
    # Initializes parser state for one WebQSP parse.
    def __init__(self):
        pass

    # Extracts return variables, filters, and triples from WebQSP SPARQL.
    def parse_query_webqsp(self, query, mid_list):

        lines = query.split('\n')
        lines = [x for x in lines if x]

        assert lines[0] != '#MANUAL SPARQL'

        prefix_stmts = []
        line_num = 0
        while True:
            l = lines[line_num]
            if l.startswith('PREFIX'):
                prefix_stmts.append(l)
            else:
                break
            line_num = line_num + 1

        next_line = lines[line_num]
        assert next_line.startswith('SELECT DISTINCT ?x')
        line_num = line_num + 1
        next_line = lines[line_num]
        assert next_line == 'WHERE {'

        if re.match(r'ORDER BY .*\?\w*.* LIMIT 1', lines[-1]):
            lines[-1] = lines[-1].replace('LIMIT 1', '').strip()
            lines.append('LIMIT 1')

        if re.match(r'LIMIT \d*', lines[-1]):
            lines[-1]='LIMIT 1'

        if lines[-1].startswith('OFFSET'):
            lines.pop(-1)

        assert lines[-1] in ['}', 'LIMIT 1']

        lines = lines[line_num:]

        filter_string_flag = not all(['FILTER (str' not in x for x in lines])

        body_lines, spec_condition, filter_lines = self.normalize_body_lines(
            lines, filter_string_flag)
        body_lines = [x.strip() for x in body_lines]

        if body_lines[0].startswith('FILTER'):
            predefined_filter0 = body_lines[0]
            predefined_filter1 = body_lines[1]

            filter_0_valid = (predefined_filter0 == f'FILTER (?x != ?c)')
            if not filter_0_valid:
                for mid in mid_list:
                    filter_0_valid = filter_0_valid or (
                        predefined_filter0 == f'FILTER (?x != {mid})')

            assert filter_0_valid

            assert predefined_filter1 == "FILTER (!isLiteral(?x) OR lang(?x) = '' OR langMatches(lang(?x), 'en'))"

            body_lines = body_lines[2:]

        assert all([(x.startswith('?') or x.startswith('ns:'))
                   for x in body_lines])

        var_dep_list = self.parse_naive_body(
            body_lines, filter_lines, '?x', spec_condition)
        s_expr = self.dep_graph_to_s_expr(var_dep_list, '?x', spec_condition)
        return s_expr

    # Normalizes WebQSP body clauses and temporal filters.
    def normalize_body_lines(self, lines, filter_string_flag=False):

        spec_condition = []

        if filter_string_flag:
            filter_lines = [x.strip() for x in lines if 'FILTER (str' in x]
            lines = [x.strip() for x in lines if 'FILTER (str' not in x]
        else:
            lines = [x.strip() for x in lines]
            filter_lines = None

        if re.match(r'FILTER \(\?\w* (>|<|>=|<=) .*',lines[-2]) \
            or re.match(r'FILTER \(xsd:integer\(\?\w*\) (>|<|>=|<=) .*',lines[-2]):

            compare_line = lines.pop(-2)
            compare_var = re.findall(r'\?\w*',compare_line)[0]
            compare_operator = re.findall(r'(>|>=|<|<=)',compare_line)[0]
            operator_mapper = {'<':'lt','<=':'le','>':'gt',">=":"ge"}
            if "^^xsd:dateTime" in compare_line:
                compare_value = re.findall(r'".*"\^\^xsd:dateTime',compare_line)[0]
            else:
                compare_value = compare_line.replace(") .","").split(" ")[-1]

            compare_value = compare_value.replace('"','')

            compare_condition = ['COMPARATIVE', operator_mapper[compare_operator],compare_var,compare_value]
            spec_condition.append(compare_condition)

        start_line = -1
        right_parantheses_line = -1
        not_exists_num = 0
        for i, line in enumerate(lines):
            if line.startswith("FILTER(NOT EXISTS"):
                not_exists_num +=1
                if start_line == -1:
                    start_line = i

            if line == '}':
                right_parantheses_line = i

        if start_line != -1:

            if not_exists_num==4:
                end_line = start_line+12
            else:
                end_line = start_line+6

            assert end_line <= right_parantheses_line

            if end_line==start_line+12:
                lines = lines[:start_line]+lines[end_line:right_parantheses_line] + \
                        lines[start_line:end_line-6]+lines[right_parantheses_line:]
            else:
                lines = lines[:start_line]+lines[end_line:right_parantheses_line] + \
                        lines[start_line:end_line]+lines[right_parantheses_line:]

        body_lines = []
        if lines[-1] == 'LIMIT 1':

            order_line = lines[-2]
            direction = 'argmax' if 'DESC(' in order_line else 'argmin'
            compare_var = re.findall(r'\?\w*', order_line)[0]

            assert(compare_var in order_line)

            _tmp_body_lines = lines[1:-3]

            hit = False
            for l in _tmp_body_lines:
                if compare_var in l :
                    if 'FILTER' in l:
                        assert 1==2

                    self.parse_assert(l.endswith(compare_var+" .")
                                      and not hit)
                    hit = True
                    arg_var, arg_r = l.split(' ')[0], l.split(' ')[1]
                    arg_r = arg_r[3:]
                else:
                    body_lines.append(l)

            superlative_cond = ['SUPERLATIVE',direction,arg_var,arg_r]
            spec_condition.append(superlative_cond)

        if body_lines:
            lines = body_lines
            range_line_num = -6
        else:
            range_line_num = -7
        if len(lines)>= abs(range_line_num) and lines[range_line_num].startswith('FILTER(NOT EXISTS {?'):

            if not body_lines:
                body_lines = lines[1:-7]
                range_lines = lines[-7:-1]
            else:
                body_lines = lines[:-6]
                range_lines = lines[-6:]
            range_prompt = range_lines[0]
            range_prompt = range_prompt[range_prompt.index(
                '{') + 1:range_prompt.index('}')]
            range_var = range_prompt.split(' ')[0]
            range_relation = range_prompt.split(' ')[1]

            range_relation = range_relation[3:]
            range_start_time = re.findall(f'".*"\^\^',range_lines[2])[0].split("^^")[0].strip('"')
            if range_start_time =='2015-08-10':
                range_start_time = 'NOW'
            range_start = range_lines[2].split(' ')[2]
            range_start = range_start[1:]
            range_start = range_start[:range_start.index('"')]

            range_end = range_lines[5].split(' ')[2]
            range_end = range_end[1:]
            range_end = range_end[:range_end.index('"')]

            range_year = range_start[:4] if range_start_time != 'NOW' else 'NOW'
            range_start_cond = ['RANGE', range_relation, range_var, range_year]
            spec_condition.append(range_start_cond)

        if not body_lines:
            body_lines = lines[1:-1]

        return body_lines, spec_condition, filter_lines

    # Converts WebQSP dependency graphs into S-expression clauses.
    def dep_graph_to_s_expr(self, var_dep_list, ret_var, spec_condition=None):
        self.parse_assert(var_dep_list[0][0] == ret_var)
        var_dep_list.reverse()
        parsed_dict = {}

        spec_var_map = {cond[2]:i for i,cond in enumerate(spec_condition)} if spec_condition else None

        for var_name, dep_relations in var_dep_list:

            dep_relations[0]
            clause = self.triplet_to_clause(
                var_name,  dep_relations[0], parsed_dict)
            for tri in dep_relations[1:]:
                n_clause = self.triplet_to_clause(var_name, tri, parsed_dict)
                clause = 'AND ({}) ({})'.format(n_clause, clause)

            if spec_var_map and var_name in spec_var_map:
                cond = spec_condition[spec_var_map[var_name]]

                if cond[0]=='SUPERLATIVE':

                    relation = cond[3]
                    clause = '{} ({}) {}'.format(
                        cond[1].upper(), clause, relation)
                elif cond[0] == 'RANGE':
                    relation, time_point = cond[1], cond[3]
                    clause = 'TC ({}) {} {}'.format(clause, relation, time_point)

                elif cond[0] == 'COMPARATIVE':
                    op = cond[1]
                    value = cond[3]
                    rel = cond[4]
                    n_clause = '{} {} {}'.format(op, rel, value)
                    clause = 'AND ({}) ({})'.format(n_clause, clause)

            parsed_dict[var_name] = clause

        res = '(' + parsed_dict[ret_var] + ')'
        res = res.replace('xsd:','http://www.w3.org/2001/XMLSchema#')
        return res

    # Maps one WebQSP triple to a JOIN-style S-expression clause.
    def triplet_to_clause(self, tgt_var, triplet, parsed_dict):
        if triplet[0] == tgt_var:
            this = triplet[0]
            other = triplet[-1]
            if other in parsed_dict:
                other = '(' + parsed_dict[other] + ')'
            return 'JOIN {} {}'.format(triplet[1], other)
        elif triplet[-1] == tgt_var:
            this = triplet[-1]
            other = triplet[0]
            if other in parsed_dict:
                other = '(' + parsed_dict[other] + ')'
            return 'JOIN (R {}) {}'.format(triplet[1], other)
        else:
            raise ParseError()

    # Parses comparison and range assertions from filter text.
    def parse_assert(self, eval):
        if not eval:
            raise ParseError()

    # Builds dependency triples and constraints from WebQSP body lines.
    def parse_naive_body(self, body_lines, filter_lines, ret_var, spec_condition=None):

        assert all([x[-1] == '.' for x in body_lines])

        if filter_lines:
            assert all(['FILTER (str' in x for x in filter_lines])

        triplets = [x.replace('"','') if "^^xsd:" in x else x for x in body_lines]
        triplets = [x.split(' ') for x in triplets]

        triplets = [x[:2] + [" ".join(x[2:-1]), x[-1]] if len(x)>4 else x for x in triplets]
        triplets = [x[:-1] if x[-1] == '.' else x for x in triplets]

        triplets = [[x[3:] if x.startswith(
            'ns:') else x for x in tri] for tri in triplets]

        triplets_pool = triplets

        var_dep_list = []
        successors = []

        dep_triplets, triplets_pool = self.resolve_dependancy(
            triplets_pool, filter_lines, ret_var, successors)
        var_dep_list.append((ret_var, dep_triplets))

        while len(successors):
            tgt_var = successors[0]
            successors = successors[1:]
            dep_triplets, triplets_pool = self.resolve_dependancy(
                triplets_pool, filter_lines, tgt_var, successors)

            if len(dep_triplets) == 0:

                if spec_condition and any([tgt_var in x for x in spec_condition]):
                    cond = []
                    for x in spec_condition:
                        if tgt_var in x:
                            cond = x
                            break

                    repeat = True
                    while repeat:

                        for (var, triplets) in var_dep_list:
                            if any([tgt_var in trip for trip in triplets]):
                                head_var = var
                                _temp_triplets = triplets[:]
                                triplets.clear()
                                for trip in _temp_triplets:
                                    if tgt_var not in trip:
                                        triplets.append(trip)
                                    else:

                                        cons_rel = trip[1]
                                        if trip[0] == head_var:
                                            reversed_direction = False
                                        else:
                                            reversed_direction = True
                                        cons_rel = f'(R {cons_rel})' if reversed_direction else cons_rel

                                if cond[0]=='COMPARATIVE':
                                    cond[2] = head_var
                                    if len(cond)<5:
                                        cond.append(cons_rel)
                                    else:
                                        cond[4] = "(JOIN " + cons_rel+" "+ cond[4]+")"
                                else:
                                    cond[2] = head_var
                                    cond[3] = "(JOIN "+ cons_rel+" "+cond[3]+")"
                                tgt_var = head_var

                        remove_idx=-1
                        for i,(var,triplets) in enumerate(var_dep_list):
                            if var == head_var:
                                if len(triplets)==0:
                                    repeat = True
                                    remove_idx = i
                                else:
                                    repeat = False
                                break

                        if remove_idx>=0:
                            var_dep_list.pop(remove_idx)
                        else:
                            repeat=False

                else:

                    assert 1 == 2
            else:
                self.parse_assert(len(dep_triplets) > 0)
                var_dep_list.append((tgt_var, dep_triplets))

        if(len(triplets_pool) != 0):
            print(triplets_pool)

        self.parse_assert(len(triplets_pool) == 0)
        return var_dep_list

    # Resolves variable dependencies into a nested WebQSP S-expression.
    def resolve_dependancy(self, triplets, filter_lines, target_var, successors):
        dep = []
        left = []
        if not triplets:

            pass
        else:
            for tri in triplets:
                if tri[0] == target_var:
                    dep.append(tri)

                    if tri[-1].startswith('?') and tri[-1] not in successors:
                        successor_var = tri[-1]
                        if filter_lines:
                            new_filter_lines = []
                            found_filter_variable = False
                            for line in filter_lines:
                                if successor_var in line:
                                    found_filter_variable = True
                                    line = line.replace(
                                        'FILTER (str(', '').replace(')', '')
                                    tuple_list = line.split('=')
                                    var = tuple_list[0].strip()
                                    value = tuple_list[1].strip()

                                    assert successor_var == var
                                    if value.isalpha():
                                        tri[-1] = value+'@en'
                                    else:
                                        tri[-1] = value

                                else:
                                    new_filter_lines.append(line)

                            if not found_filter_variable:

                                successors.append(successor_var)

                            filter_lines = new_filter_lines

                        else:

                            successors.append(successor_var)
                elif tri[-1] == target_var:
                    dep.append(tri)

                    if tri[0].startswith('?') and tri[0] not in successors:
                        successors.append(tri[0])
                else:
                    left.append(tri)
        return dep, left

# Converts one WebQSP parse object into an S-expression example.
def convert_parse_instance(parse):
    sparql = parse['Sparql']

    try:
        s_expr = parser.parse_query(sparql, parse['TopicEntityMid'])

    except AssertionError:
        s_expr = 'null'

    parse['SExpr'] = s_expr
    return parse, s_expr != 'null'

# Converts a WebQSP S-expression back into executable SPARQL.
def webq_s_expr_to_sparql_query(s_expr):
    ast = parse_s_expr(s_expr)

# Executes a converted WebQSP S-expression for validation.
def execute_webq_s_expr(s_expr):
    try:
        sparql_query = lisp_to_sparql(s_expr)
        print(f'Transformed sparql:\n{sparql_query}')
        denotation = execute_query(sparql_query)
    except:
        denotation = []
    return denotation

# Adds generated S-expressions to WebQSP train and test files.
def augment_with_s_expr_webqsp(split, check_execute_accuracy=False):

    dataset = load_json(f'data/WebQSP/origin/WebQSP.{split}.json')
    dataset = dataset['Questions']

    total_num = 0
    hit_num = 0
    execute_hit_num = 0
    failed_instances = []
    for i,data in tqdm(enumerate(dataset), total=len(dataset)):

        parses = data['Parses']
        for parse in parses:
            total_num += 1
            sparql = parse['Sparql']

            instance, flag_success = convert_webqsp_sparql_instance(sparql, parse)
            if flag_success:
                hit_num += 1
                if check_execute_accuracy:
                    execute_right_flag = False
                    try:
                        execute_ans = execute_query_with_odbc(lisp_to_sparql(instance['SExpr']))
                        execute_ans = [res.replace("http://rdf.freebase.com/ns/",'') for res in execute_ans]
                        if 'Answers' in parse:
                            gold_ans = [ans['AnswerArgument'] for ans in parse['Answers']]
                        else:
                            gold_ans = execute_query_with_odbc(parse['Sparql'])
                            gold_ans = [res.replace("http://rdf.freebase.com/ns/",'') for res in gold_ans]

                        if set(execute_ans) == set(gold_ans):
                            execute_hit_num +=1
                            execute_right_flag = True

                        else:
                            temp = execute_query_with_odbc(lisp_to_sparql(instance['SExpr']))
                        instance['SExpr_execute_right'] = execute_right_flag
                    except Exception:
                        temp = execute_query_with_odbc(lisp_to_sparql(instance['SExpr']))

                        instance['SExpr_execute_right'] = execute_right_flag
                    if not execute_right_flag:
                        pass

            else:

                failed_instances.append(instance)

        if (i+1)%100==0:
            print(f'In the First {i+1} questions, S-Expression Gen rate [{split}]: {hit_num}, {total_num}, {hit_num/total_num}, {i+1}')
            if check_execute_accuracy:
                    print(f'In the First {i+1} questions, Execute right rate [{split}]: {execute_hit_num}, {total_num}, {execute_hit_num/total_num}, {i+1}', )

    print(f'S-Expression Gen rate [{split}]: {hit_num}, {total_num}, {hit_num/total_num}, {len(dataset)}')
    print(f'Execute right rate [{split}]: {execute_hit_num}, {total_num}, {execute_hit_num/total_num}, {len(dataset)}', )

    sexpr_dir = 'data/WebQSP/sexpr'
    if not os.path.exists(sexpr_dir):
        os.makedirs(sexpr_dir)

    print(f'Writing S_Expression Results into {sexpr_dir}/WebQSP.{split}.expr.json')

    dump_json(dataset, f'{sexpr_dir}/WebQSP.{split}.expr.json', indent=4)

# Converts a raw WebQSP SPARQL instance into S-expression form.
def convert_webqsp_sparql_instance(sparql, origin_data):

    mid_list = [f'ns:{origin_data["TopicEntityMid"]}']

    try:
        s_expr = parser.parse_query_webqsp(sparql, mid_list)
    except AssertionError:
        if '#MANUAL SPARQL' not in sparql:
            print(f'Error processing sparql: {sparql}')
        s_expr = 'null'

    origin_data['SExpr'] = s_expr
    return origin_data, s_expr != 'null'

# Extracts macro templates from SPARQL queries with topic entities.
def find_macro_template_from_query(query, topic_mid):

    lines = query.split('\n')
    lines = [x for x in lines if x]

    assert lines[0] != '#MANUAL SPARQL'

    prefix_stmts = []
    line_num = 0
    while True:
        l = lines[line_num]
        if l.startswith('PREFIX'):
            prefix_stmts.append(l)
        else:
            break
        line_num = line_num + 1

    next_line = lines[line_num]
    assert next_line.startswith('SELECT DISTINCT ?x')
    line_num = line_num + 1
    next_line = lines[line_num]
    assert next_line == 'WHERE {'
    assert lines[-1] in ['}', 'LIMIT 1']

    lines = lines[line_num:]
    assert all(['FILTER (str' not in x for x in lines])

    return check_time_macro_from_body_lines(lines)

# Detects temporal macro patterns in WebQSP body clauses.
def check_time_macro_from_body_lines(lines):

    if lines[-4].startswith('FILTER(NOT EXISTS {?'):

        body_lines = lines[1:-7]
        range_lines = lines[-7:-1]
        range_prompt_start = range_lines[0]
        range_prompt_start = range_prompt_start[range_prompt_start.index(
            '{') + 1:range_prompt_start.index('}')]
        range_relation_start = range_prompt_start.split(' ')[1]

        range_prompt_end = range_lines[3]
        range_prompt_end = range_prompt_end[range_prompt_end.index(
            '{') + 1:range_prompt_end.index('}')]
        range_relation_end = range_prompt_end.split(' ')[1]

        assert range_relation_start.split(
            '.')[:2] == range_relation_end.split('.')[:2]
        start_suffix = range_relation_start.split('.')[-1]
        end_suffix = range_relation_end.split('.')[-1]
        prefix = '.'.join(range_relation_start.split('.')[:2])[3:]
        return prefix, start_suffix, end_suffix
    else:
        return None

# Builds macro template annotations for a WebQSP parse.
def extract_macro_template_from_instance(parse):
    sparql = parse['Sparql']

    try:
        return find_macro_template_from_query(sparql, parse['TopicEntityMid'])
    except AssertionError:
        return None

# Runs the WebQSP SPARQL-to-S-expression preprocessing pipeline.
def parse_webqsp_sparql(check_execute_accuracy=False):
    augment_with_s_expr_webqsp('train',check_execute_accuracy)

    augment_with_s_expr_webqsp('test',check_execute_accuracy)

if __name__ == '__main__':

    parser = Parser()
    parse_webqsp_sparql(check_execute_accuracy=False)
