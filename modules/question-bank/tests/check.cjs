const assert = require('node:assert/strict');
const Ajv = require('ajv');
const ajv = new Ajv({allErrors:true});
const read = p => require('../'+p+'.json');
for (const name of ['bank','escalation','answer']) {
 const test=ajv.compile(read('schemas/'+name+'.schema'));
 assert(test(read('examples/'+name)),JSON.stringify(test.errors));
 assert(!test({}), 'Empty record accepted');
}
const bank=read('examples/bank'),task=read('examples/escalation'),answer=read('examples/answer');
assert.equal(new Set(bank.plans.map(p=>p.iri)).size,4);
for(const p of bank.plans){
 for(const key of ['presence','coverage','resolve','extract','verify'])assert(p[key].includes('{subject}'));
 assert(p.verify.includes('{value}'));
}
assert(bank.plans.some(p=>p.iri===task.property&&p.range===task.expectedRange));
assert.equal(answer.taskId,task.taskId);
assert.equal(answer.status==='supported',answer.values.length>0);
for(const v of answer.values){
 const sentence=task.evidence.find(s=>s.id===v.sentenceId);
 assert(sentence.text.includes(v.quote)&&v.quote.includes(v.raw));
 assert(read('examples/systemone').state.includes(sentence.text));
}
// Illustrative single-candidate branch and explicit residual check.
function route(r){
 if(r.budgetStop)return 'defer';
 if(r.truncated)return 'retry';
 if(r.conflict)return 'review';
 if(r.undisclosed)return 'unresolved';
 if(r.presence<.10)return 'skip';
 if(r.presence<=.85)return 'expand';
 if(r.missingSubject)return 'find_subject';
 if(r.empty||r.residual||r.coverage<=.90||r.top<.85||r.top-r.second<.20)return 'extract';
 return 'verify';
}
const cases=read('tests/routes');
for(const c of cases)assert.equal(route(c),c.expected,c.name);
console.log('PASS: 3 schemas, 4 property plans, evidence linkage and '+cases.length+' route fixtures');
