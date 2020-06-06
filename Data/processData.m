%13 Dec 2017
%This function is used to process the data files in which it removes the
%motif from the middle + adding P or N at the end of the sample

%Note:
%to run this file you nedd to edit the path of the file to be processed and
%the output file where it should be safed.

%Input Des:
%File to be processed, length of each sample, motif, downstream region,
%positive or negative sample.

%As a condition, the motif should be in the middle and surrounded by 300
%nucleotides in both upstream and downstream

%Arguments details:
%path: where the fasta files located 
%path2: where the processed files will be saved
%TotalLen: Sequence total length
%motif: 'ATG' for TIS, or any of the PAS motifs
%flankingLen: the flanking region length which should be 300
%type: either pos or neg
%sp: species abbreviation 
%tag: either PAS or TIS

function [count] = processData(path,path2, TotalLen, motif,flankingLen,type,sp,tag)

%********************convert fasta to text***************************

system(sprintf('cat %s/%s_%s_%s.fa | grep -v ''>'' >  %s/%s_%s_%s.txt',path,sp,motif,tag,path,sp,motif,tag));

%********************Remove motive and add label***************************

if strcmp(type,'pos')
    fid = fopen(sprintf('%s/%s_%s_%s.txt',path,sp,motif,tag));
    fid2 = fopen(sprintf('%s/%s_%s_%s.txt',path2,sp,motif,tag),'w');
elseif strcmp(type,'neg')
    fid = fopen(sprintf('%s/%s_neg%s_%s.txt',path,sp,motif,tag));
    fid2 = fopen(sprintf('%s/%s_neg%s_%s.txt',path2,sp,motif,tag),'w');
end

count=0;
count2=0;

while ~feof(fid)
    line = fgetl(fid);
       
    if strcmp(type,'pos')
        if isempty(find(line(1:TotalLen)=='N',1))
            fprintf(fid2,'%s%sP\n',line(1:flankingLen),line(flankingLen+length(motif)+1:TotalLen));
            count=count+1;
        else
            count2=count2+1;
        end
        
    elseif strcmp(type,'neg')
        if isempty(find(line(1:TotalLen)=='N',1))
            fprintf(fid2,'%s%sN\n',line(1:flankingLen),line(flankingLen+length(motif)+1:TotalLen));
            count=count+1;
        else
            count2=count2+1;
        end
    end
end

fclose(fid);

fprintf('There is %d %s samples with N bases\n',count2,type);

end %end of function



