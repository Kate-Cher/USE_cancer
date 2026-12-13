
import warnings
warnings.simplefilter('ignore')

from collections import Iterable
import pandas as pd 
import numpy as np
import time
import scipy.stats as stats
from sys import argv
import glob
import concurrent.futures
from itertools import repeat
import io
import subprocess
import psycopg2
from pandasql import sqldf
from scipy.stats import norm
import time


# ### Collect counts from ipsa output to db

# In[34]:


def flatten(xs):
    for x in xs:
        if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
            yield from flatten(x)
        else:
            yield x
            
def get_counts(file, se):
    filename = file.split("/")[-1].split(".")[0]
    df = pd.read_csv(file, sep = "\t", header = None, usecols=[0,1], names=["SE",filename])
    out = pd.merge(se,df, how = "left", on = "SE").fillna(0)
    out.index = out.SE
    return out.drop('SE',axis=1)


def read_shell(command, **kwargs):
    proc = subprocess.Popen(command, 
                            shell=True,
                            stdout=subprocess.PIPE, 
                            stderr=subprocess.PIPE)
    output, error = proc.communicate()

    if proc.returncode == 0:
        with io.StringIO(output.decode()) as buffer:
            return pd.read_table(buffer, **kwargs)
    else:
        raise Exception(error.decode())

def collect_counts(mask, ncores=None, se=None, step=100):
    if isinstance(mask, str):
        files = sorted(list(glob.glob(mask)))
    else:
        files = sorted(list(mask))
    if se is None:
        command = f'zcat {mask} | cut -f1 | sort -u'
        se = read_shell(command, header=None, names=['SE'])
    counts = []
    start_time = time.time()
    print("#-----starting parallel extraction of counts")
    with concurrent.futures.ProcessPoolExecutor(max_workers=ncores) as executor:
        it=0
        for out in executor.map(get_counts, files, repeat(se)):
            counts.append(out)
            if it%step==0:
                print(f"{it} columns processed, time since start: {time.time()-start_time}")
            it+=1
    counts = pd.concat(counts,axis=1)
    return counts

def csv2db(counts, table_cols, table_file, order_file, conn):
    order = pd.DataFrame(counts.columns).reset_index()
    order.columns = ['sample_num','sample_id']
    counts.fillna(0, inplace=True)
    counts['counts'] = counts.astype('int').astype('str').apply(list,axis=1).apply(lambda x: '{'+",".join(x)+'}')
    table = counts['counts'].reset_index()
    table.columns = table_cols
    table.to_csv(table_file, index=False, header=False)
    order.to_csv(order_file, index=False)
    
    table_name = table_file.split('/')[-1].split('.')[0]
    sql = f'''SELECT EXISTS (
       SELECT FROM information_schema.tables 
       WHERE  table_name   = '{table_name}'
       );'''
    cur  = conn.cursor()
    cur.execute(sql)
    res = cur.fetchall()
    conn.commit()
    if next(flatten(res)):
        cur  = conn.cursor()
        cur.execute(f'drop table {table_name};')
        conn.commit()
    cur = conn.cursor()
    sql = f'''create table {table_name} ({table_cols[0]} varchar(255) primary key, {table_cols[1]} int[]);'''
    cur.execute(sql)
    sql = f'''copy {table_name} from '{table_file}' csv;'''
    cur.execute(sql)
    conn.commit()  

def get_psi(catalog,data,event_col = ['event_id'], 
            nmd_col = 'transcript_biotype', 
            nmd_tag = 'nonsense_mediated_decay',sample_order=None):
    samplecols = data.columns.tolist()
    data = data.reset_index().rename(columns={'SE':'long_id'})
    data = catalog.merge(data,how='inner')
    meta = data[[i for i in data.columns if i not in samplecols]]
    arr = data[samplecols].fillna(0).mul(data.coef, axis=0)
    data = pd.concat([meta,arr],axis=1)    
    
    data[nmd_col] = (data[nmd_col]==nmd_tag).map({True: 'num', False: 'other'})
    data = data.groupby([*event_col,nmd_col], observed=True)[arr.columns].agg(sum).reset_index()
    data = data.melt(id_vars = [*event_col,nmd_col],
                     var_name = 'sample_num', value_name='count').pivot(index=[*event_col,'sample_num'], 
                                                                       columns=nmd_col).reset_index().fillna(0)
                                                                   
    data.columns = [i[0] if i[1]=='' else i[1] for i in data.columns]
    data['denom'] = data.num+data.other
    data['psi'] = data.num/data.denom
    data.drop(['other'], axis=1, inplace=True)
    
    if sample_order is not None:
        sample_order = pd.read_csv(sample_order)
        data = data.merge(sample_order).drop('sample_num', axis=1)
    else:
        data.rename(columns={'sample_num':'sample_id'},inplace=True)
    return data

# ### Retrieve counts of selected events from db to calculate psi

# In[144]:
def retrieve_data(df, conn, sqlscols = ['site_long_id', 'site_counts'], 
                  sqljcols = ['junction_long_id', 'junction_counts'], 
                  sqlstab = 'all_tcga_site_counts', sqljtab = 'all_tcga_junction_counts'):
    sites = "','".join(df[df.jtype=='site'].long_id.unique())
    junctions = "','".join(df[df.jtype=='junction'].long_id.unique())
    sqls = f"select {', '.join(sqlscols)} from {sqlstab} where {sqlscols[0]} in ('{sites}')"
    sqlj = f"select {', '.join(sqljcols)} from {sqljtab} where {sqljcols[0]} in ('{junctions}')"
    sites = pd.read_sql_query(sqls, conn)
    junctions = pd.read_sql_query(sqlj, conn)
    print('loaded')
    sites.columns = ['long_id','counts']
    junctions.columns = ['long_id','counts']
    data = pd.concat([junctions,sites])
    data = df.merge(data,how='inner')    
    return data

def _retrieve_psi(data,event_col = 'event_id', 
            nmd_col = 'transcript_biotype', 
            nmd_tag = 'nonsense_mediated_decay',sample_order=None):
    arr = pd.DataFrame(data.counts.tolist(), index= data.index).fillna(0)
    arr = arr.mul(data.coef, axis=0)
    data = pd.concat([data.drop('counts',axis=1),arr],axis=1)
    
    
    data[nmd_col] = (data[nmd_col]==nmd_tag).map({True: 'nmd', False: 'coding'})
    data = data.groupby([event_col,nmd_col])[arr.columns].agg(sum).reset_index()
    data = data.melt(id_vars = [event_col,nmd_col], 
                     var_name = 'sample_num', value_name='count').pivot(index=[event_col,'sample_num'], 
                                                                       columns=nmd_col).reset_index().fillna(0)
                                                                   
    data.columns = [i[0] if i[1]=='' else i[1] for i in data.columns]
    data['denom'] = data.coding+data.nmd
    data['psi'] = data.nmd/data.denom
    data.drop(['coding'], axis=1, inplace=True)
    
    if sample_order is not None:
        sample_order = pd.read_csv(sample_order)
        data = data.merge(sample_order).drop('sample_num', axis=1)
    else:
        data.rename(columns={'sample_num':'sample_id'},inplace=True)
    return data

def retrieve_psi(df, conn, sqlscols = ['site_long_id', 'counts'], 
                     sqljcols = ['junction_long_id', 'counts'], 
                     sqlstab = 'all_tcga_site_counts', sqljtab = 'all_tcga_junction_counts',
                     event_col = 'event_id', nmd_col = 'transcript_biotype', nmd_tag = 'nonsense_mediated_decay',
                     sample_order=None):
    #df contains columns 'long_id', 'jtype', 'coef', 'transcript_biotype'
    if nmd_tag not in df[nmd_col].unique():
        raise Exception('nmd_tag not in nmd_col')
    data = retrieve_data(df, conn, sqlscols=sqlscols, sqljcols=sqljcols, sqlstab=sqlstab, sqljtab=sqljtab)
    print('loaded')
    data = _retrieve_psi(data,event_col = event_col, nmd_col = nmd_col, 
                         nmd_tag = nmd_tag,sample_order = sample_order)
    return data

def retrieve_unique_long_ids(conn, sqljcols = ['junction_long_id', 'counts'], sqljtab = 'all_tcga_junction_counts'):
    sql = f'select {sqljcols[0]} from {sqljtab};'
    visible = pd.read_sql_query(sql, conn).rename(columns={sqljcols[0]:'long_id'})
    return visible
def retrieve_psi_unannotated(df, conn, sqlscols = ['site_long_id', 'site_counts'], 
                     sqljcols = ['junction_long_id', 'junction_counts'], 
                     sqlstab = 'all_tcga_site_counts', sqljtab = 'all_tcga_junction_counts',
                     metadata = None, meta_col = None,
                     event_col = 'event_id', nmd_col = 'transcript_biotype', nmd_tag = 'nonsense_mediated_decay',
                     annotated_junctions = '~/unproductive_splicing/USE_catalog/\
                         annotated_vs_not/annotated_junctions_of_coding_genes.tsv'):
#unannotated visible junctions
    annj = set(pd.read_csv(annotated_junctions,sep='\t').long_id)
    noann = retrieve_unique_long_ids(conn, sqljcols=sqljcols, sqljtab=sqljtab)
    noann = noann[~noann.long_id.isin(annj)].reset_index(drop=True)
    aa = pd.DataFrame(noann.long_id.str.split('_').tolist(), columns = ['chrn','jstart','jend','strand'], index=noann.index)
    noann = pd.concat([noann,aa],axis=1).drop_duplicates()
    noann[['jstart','jend']] = noann[['jstart','jend']].astype('int')
    #event intervals
    event_intervals = df[['event_id','long_id','interval_start','interval_end']].drop_duplicates()
    aa = pd.DataFrame(event_intervals.long_id.str.split('_').tolist(), 
                      columns = ['chrn','start','end','strand'], index = event_intervals.index).drop(['start','end'],axis=1)
    event_intervals = pd.concat([event_intervals,aa],axis=1).drop('long_id',axis=1).drop_duplicates()  
#join intervals and unannotated junctions that intersect wth them
    pysqldf = lambda q: sqldf(q, globals())
    cond_join= '''
        SELECT *
        FROM event_intervals as df_left
        JOIN noann as df_right
        ON (df_left.chrn = df_right.chrn) 
        AND (df_left.strand = df_right.strand) 
        AND (NOT ((df_left.interval_end<df_right.jstart) OR (df_left.interval_start>df_right.jend)))
    '''
    noannm = pysqldf(cond_join)
    condition = ((noannm.interval_end<noannm.jstart) | (noannm.interval_start>noannm.jend))
    noannm = noannm[~condition][['nmd_transcript_id','long_id']]
    noannm['junction_type'] = 'unannotated'
    noannm['jtype'] = 'junction'
#concatenate junctions of types mane,nmd,coding,unannotated
    annot = df.copy()
    annot['junction_type'] = 'coding'
    annot.loc[annot.mane==1,'junction_type'] = 'mane'
    annot.loc[annot.transcript_biotype=='nonsense_mediated_decay','junction_type'] = 'nmd'
    
    junction_types = pd.concat([annot,noannm]).sort_values(['event_id','junction_type'])

    data = retrieve_data(junction_types, conn, sqlscols=sqlscols, sqljcols=sqljcols, sqlstab=sqlstab, sqljtab=sqljtab)
    print('loaded')
    data['count'] = data.counts.apply(sum)
    data[['long_id','count']]
    
    arr = pd.DataFrame(data.counts.tolist(), index= data.index).fillna(0)
    data = pd.concat([data.drop('counts',axis=1),arr],axis=1)
    #!!! дописать. Оценка доли неаннотированных событий
    
    
    
### Process raw data
    
#random-effects summary

def twoSampZ(X1, X2, sd1, sd2):
    pooledSE = np.sqrt(sd1**2 + sd2**2)
    z = (X1 - X2)/pooledSE
    pval = 2*(norm.sf(abs(z)))
    return round(z, 3), pval                              
def customRE(ctrl,cancer,psicol):
    yctl = sum((ctrl[psicol]/ctrl.var_eff))/sum(1/ctrl.var_eff)
    Qctl = sum((ctrl[psicol]-yctl)**2/ctrl.var_eff)
    if len(ctrl)>1:
        tctl = (Qctl+1-len(ctrl))/(sum(1/ctrl.var_eff) - (sum(1/ctrl.var_eff**2))/(sum(1/ctrl.var_eff)))
    else:
        tctl=0
    ctrl['manual_tau'] = max([0,tctl])
    ctrl['manual_weight'] = 1/(ctrl.var_eff+ctrl.manual_tau)
    ctrl_mean = sum(ctrl.manual_weight*ctrl[psicol])/sum(ctrl.manual_weight)
    ctrl_sd = sum(ctrl.manual_weight)**(-0.5)
    
    ycancer = sum((cancer[psicol]/cancer.var_eff))/sum(1/cancer.var_eff)
    Qcancer = sum((cancer[psicol]-ycancer)**2/cancer.var_eff)
    if len(cancer)>1:
        tcancer = (Qcancer+1-len(cancer))/(sum(1/cancer.var_eff) - (sum(1/cancer.var_eff**2))/(sum(1/cancer.var_eff)))
    else:
        tcancer=0
    cancer['manual_tau'] = max([0,tcancer])
    cancer['manual_weight'] = 1/(cancer.var_eff+cancer.manual_tau)
    cancer_mean = sum(cancer.manual_weight*cancer[psicol])/sum(cancer.manual_weight)
    cancer_sd = sum(cancer.manual_weight)**(-0.5)
    return cancer_mean,ctrl_mean,cancer_sd,ctrl_sd
def get_random_effects_psi(df, psicol='psi', denom_col='denom', groupcol='sample_type', ctrl_val='ctrl', istransformed=False):
    df = df[df[psicol].notna()]
    if not istransformed:
        df[psicol] = np.arcsin(np.sqrt(df[psicol]))
    df['var_eff'] = 1/(4*df[denom_col]+2)
    ctrl = df[df[groupcol]==ctrl_val]
    cancer = df[df[groupcol]!=ctrl_val]
    ctrl_denom,cancer_denom = np.nanmedian(ctrl[denom_col]),np.nanmedian(cancer[denom_col])
    cancer_mean,ctrl_mean,cancer_sd,ctrl_sd = customRE(ctrl,cancer,psicol=psicol)
    pval = twoSampZ(cancer_mean,ctrl_mean,cancer_sd,ctrl_sd)[1]
    cancer_mean,ctrl_mean = np.sin(cancer_mean)**2,np.sin(ctrl_mean)**2
    return [cancer_mean,ctrl_mean,pval,cancer_denom,ctrl_denom]


def do_parallel(df,groupcols,func,threads=4):
    results = []
    start_time = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=threads) as executor:
        futures = dict()
        for key, temp in df.groupby(groupcols):
            futures[executor.submit(func, temp)] = key
        print(f'tasks created, time: {round((time.time()-start_time)/60, 2)} min')
        i=0
        for future in concurrent.futures.as_completed(futures):
                try:
                    res = future.result()
                except Exception as e:
                    print(futures[future])
                    print(e)
                    continue
                if res is None:
                    continue
                results.append(res)
                i+=1
                if i%1000==0:
                    print(f'Done {i} groups, time: {round((time.time()-start_time)/60, 2)} min')
    return results